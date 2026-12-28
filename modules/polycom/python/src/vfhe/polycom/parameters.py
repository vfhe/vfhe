# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Parameters of the commitment schemes for a target soundness:
`basefold_parameters`, and `whir_parameters` at the end of the file.

`basefold_parameters` chooses the general foldable code (`k0`, `c`, `d`) and
the number of queries `rep` of a basefold opening so that the soundness error
`BasefoldEval.soundness_error` reports is at most `2^-security_bits`, and
among the choices that reach it, the one with the smallest proof.

The bound is [ZCF24]'s soundness theorem as [CCCFGS26] states it (its
appendix on BaseFold): for `gamma, delta` in `(0, 1)` with

    delta < J_gamma(J_gamma(Delta))  and  3 delta - d gamma < Delta,
    J_gamma(x) = 1 - sqrt(1 - x (1 - gamma)),

where `Delta` is the relative minimum distance of the depth-`d` code, an
evaluation proof is accepted with probability at most
`2d / (gamma^3 |F|) + (1 - delta + gamma d)^rep` when the claim is false
(plus the batching terms of a bundle of claims). `delta` is a proximity
parameter derived from the distance, not the distance itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vfhe.arith import ExtensionField, Field, RNSRing
from vfhe.crypto import DIGEST_LEN

from .basefold import (
    Basefold,
    BasefoldEval,
    BasefoldMessages,
    basefold_soundness_error,
)
from .code import FoldableRS, foldable_relative_distance
from .field_code import TWIST_FIELDS, FieldFoldableRS
from .whir import (
    Whir,
    WhirEval,
    WhirMessages,
    _bundle_terms,
    _challenge_field,
    _field_terms,
    whir_proximity,
    whir_soundness_error,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

# The offsets of gamma above its least admissible value that the search tries:
# a half-decade grid, 10^-2 to 10^-7.5.
_GAPS = tuple(10 ** (-i / 2) for i in range(4, 16))


@dataclass(frozen=True)
class BasefoldParameters:
    """What `basefold_parameters` chose.

    `FieldFoldableRS(field, k0, c, d)` or `FoldableRS(ring, k0, c, d)` is the
    code, `Basefold(code, schedule, hiding=hiding)` the scheme and
    `BasefoldEval(scheme, rep)` the evaluation protocol. A hiding scheme's
    code has one variable more than the committed polynomials, the encoding
    randomness, so `d` counts it. `distance` is the code's
    `relative_distance`, `gamma` and `delta` the arguments of
    `BasefoldEval.soundness_error` that give `soundness_error`, and
    `proof_bits` the size estimate the choice minimized.
    """

    k0: int
    c: int
    d: int
    rep: int
    schedule: tuple[int, ...]
    distance: float
    gamma: float
    delta: float
    soundness_error: float
    proof_bits: float
    hiding: bool = False

    @property
    def n0(self) -> int:
        """The length of the base codeword."""
        return self.c * self.k0

    @property
    def num_vars(self) -> int:
        """The variables of the committed polynomials."""
        return self.d + self.k0.bit_length() - 1 - self.hiding


def _johnson(gamma: float, x: float) -> float:
    """`J_gamma(x) = 1 - sqrt(1 - x (1 - gamma))`."""
    return 1 - math.sqrt(1 - x * (1 - gamma))


def _twist_bits(domain: Field | RNSRing, twist_field: str | None) -> float:
    """`log2` of the size of the field the general code's twists are drawn
    from, the field size of its distance bound: what `relative_distance`
    uses on a `FieldFoldableRS` or `FoldableRS` built over `domain` with
    `twist_field` (the class's default when None)."""
    if twist_field is not None and twist_field not in TWIST_FIELDS:
        raise ValueError(
            f"twist_field must be one of {TWIST_FIELDS}, got {twist_field!r}"
        )
    if isinstance(domain, Field):
        if (
            twist_field == "prime"
            and isinstance(domain, ExtensionField)
            and domain.d > 1
        ):
            return math.log2(domain.prime)
        return math.log2(domain.order)
    bits = math.log2(min(domain.primes))
    if twist_field is None:
        twist_field = "field" if domain.split_degree > 1 else "prime"
    return bits * domain.split_degree if twist_field == "field" else bits


def _element_bits(domain: Field | RNSRing) -> float:
    """The bits of one element of `domain`: `log2 |F|` for a field,
    `N log2 q` for `R_q`."""
    if isinstance(domain, Field):
        return math.log2(domain.order)
    return domain.N * sum(math.log2(p) for p in domain.primes)


def _expected_multiproof_digests(depth: int, queries: int) -> float:
    """The expected number of digests in the multiproof of `queries` leaves
    of a tree of depth `depth` (`Merkle.open_multiproof`), for positions
    drawn uniformly and independently.

    A node `j` levels below the root has its sibling in the multiproof when
    a query falls below it and none below the sibling: of the `2^j` nodes of
    that level, a fraction ``(1 - 2^-j)^q - (1 - 2^(1-j))^q``.
    """
    return sum(
        2.0**j * ((1 - 2.0**-j) ** queries - (1 - 2.0 ** (1 - j)) ** queries)
        for j in range(1, depth + 1)
    )


def _message_bits(
    element_bits: float,
    digest_bits: int,
    k0: int,
    d: int,
    rep: int,
    num_vars: int,
    claims: int,
    polynomials: int,
    hiding: bool = False,
) -> float:
    """The size of an opening's messages under the default schedule, the
    multiproofs left out: `d` round messages of three elements, `d - 1`
    roots, the `k0`-entry base table, and for each query a pair at every
    level from `d` down to 1, the top level's once per polynomial. A bundle
    of claims adds the common-point sumcheck, counted as if the points were
    distinct: `num_vars` rounds of three elements and one value per
    polynomial. A hiding scheme's mask is one more polynomial at the top
    level, added after the common-point sumcheck, and the proof also
    carries the mask's root and value, the combination's value and a salt
    per opened first-layer leaf."""
    combined = polynomials + hiding
    elements = 3 * d + k0 + 2 * rep * (d - 1 + combined)
    digests = d - 1
    if claims > 1:
        elements += 3 * num_vars + polynomials
    if hiding:
        elements += 2
        digests += 1 + rep * combined
    return elements * element_bits + digests * digest_bits


def _proof_bits(
    element_bits: float,
    digest_bits: int,
    k0: int,
    n0: int,
    d: int,
    rep: int,
    num_vars: int,
    claims: int,
    polynomials: int,
    hiding: bool = False,
) -> float:
    """The expected size of an opening under the default schedule: its
    messages (`_message_bits`) and one multiproof of the `rep` queried
    leaves per tree (`_expected_multiproof_digests`). The tree of level `l`,
    from `d` down to 1, has depth `log2 n_l - 1`; the top level has one
    tree per polynomial, and one more for a hiding scheme's mask. The
    queries' positions are counted as uniform and independent in every
    tree."""
    log_n0 = n0.bit_length() - 1
    digests = (polynomials + hiding) * _expected_multiproof_digests(
        log_n0 + d - 1, rep
    ) + sum(
        _expected_multiproof_digests(log_n0 + level - 1, rep) for level in range(1, d)
    )
    return (
        _message_bits(
            element_bits, digest_bits, k0, d, rep, num_vars, claims, polynomials, hiding
        )
        + digests * digest_bits
    )


def basefold_parameters(
    domain: Field | RNSRing,
    num_vars: int,
    security_bits: int = 128,
    *,
    claims: int = 1,
    polynomials: int = 1,
    twist_field: str | None = None,
    bound: str = "cccfgs26",
    max_k0: int | None = None,
    inverse_rates: tuple[int, ...] = (2, 4),
    digest_bits: int = 8 * DIGEST_LEN,
    hiding: bool = False,
) -> BasefoldParameters:
    """The basefold parameters for opening `num_vars`-variate multilinear
    polynomials over `domain` -- a field, or `R_q` as an `RNSRing` -- with
    soundness error at most `2^-security_bits`, by the general foldable code
    [ZCF24] and the default schedule, one fold per committed codeword, which
    is what the soundness theorem covers.

    The search is the one of the parameter estimator of [CCCFGS26], run on
    the library's bounds. For every base dimension
    `k0 = 2^i <= max_k0` that leaves `d = num_vars - i >= 1` folds, and
    every inverse rate `c` in `inverse_rates`:

    - `Delta` is `foldable_relative_distance(k0, c, d, ...)` with `bound`,
      the value `relative_distance` reports on the code these parameters
      build; its field is the one the twists are drawn from, chosen by
      `twist_field` as the code classes do (their own default when None:
      the whole field for `FieldFoldableRS`, and for `FoldableRS` the
      residue fields `F_(p^d)` on a split ring and `F_p` otherwise);
    - `gamma = gamma_0 + g` for every `g` in a half-decade grid from
      `10^-2` to `10^-7.5`, where `gamma_0` makes `2d / (gamma^3 |A|)` the
      whole budget left by the batching terms;
    - `delta = (1 - 2^-20) min((Delta + d gamma) / 3, J_gamma(J_gamma(Delta)))`,
      just below the supremum the theorem admits, so that both of its
      conditions hold strictly;
    - `rep` is the fewest queries for which `basefold_soundness_error`, the
      expression `BasefoldEval.soundness_error` reports, is at most
      `2^-security_bits`, and it must be below `n0 = c k0`, as `BasefoldEval`
      requires.

    The candidate with the smallest `proof_bits` is returned: the round
    messages, the roots, the base table, the queries' pairs and the
    expected multiproofs of one opening, with elements of `log2 |F|` bits over a field and
    `N log2 q` over `R_q`, and digests of `digest_bits`. `|A|` is the
    domain's `exceptional_set_size`, the set the challenges come from.

    `claims` and `polynomials` describe a bundle opened together, as
    `soundness_error` takes them. They enter the bound only through its
    batching terms, ``(2 num_vars + claims - 1) / |A|`` when ``claims > 1``
    and ``(polynomials - 1) / |A|``: the parameters chosen for one claim,
    opened as a bundle, have the error reported plus those terms. `max_k0`
    bounds the base table the verifier re-encodes in full; its default,
    256, and `inverse_rates` are the estimator's search space.

    With `hiding`, the parameters are those of a hiding scheme
    (`Basefold(..., hiding=True)`) over the general code: the code has
    `num_vars + 1` variables, the mask is one more polynomial of the
    bundle, and the proof also carries the mask's root and value, the
    combination's value and a salt per opened first-layer leaf. A proof
    keeps a commitment hiding for at most `k0 / 2` queries, so only codes
    with `k0 >= 2 rep` are candidates, and `max_k0` defaults to 1024, which
    admits `rep <= 512`.

    Raises `ValueError` when no candidate reaches the target, which is
    always the case when `|A|` is below about `2^security_bits`: the first
    term of the bound then exceeds the target for every `gamma < 1`.
    """
    if num_vars < 1:
        raise ValueError(f"num_vars must be at least 1, got {num_vars}")
    if claims < 1 or polynomials < 1 or polynomials > claims:
        raise ValueError(
            "a bundle has at least one claim per polynomial and one polynomial, "
            f"got claims = {claims}, polynomials = {polynomials}"
        )
    if max_k0 is None:
        max_k0 = 1024 if hiding else 256
    for name, value in (("max_k0", max_k0), *(("c", c) for c in inverse_rates)):
        if value < 1 or value & (value - 1):
            raise ValueError(f"{name} must be a power of two, got {value}")
    field_bits = _twist_bits(domain, twist_field)
    element_bits = _element_bits(domain)
    if hiding and not isinstance(domain, Field):
        raise ValueError("hiding commitments need a field, not R_q")
    size = domain.exceptional_set_size
    target = 2.0**-security_bits
    # The code's variables, and the polynomials of the combination the
    # opening proves: a hiding scheme adds the encoding randomness and the
    # mask.
    code_vars = num_vars + hiding
    combined = polynomials + hiding
    batching = ((2 * code_vars + claims - 1) if claims > 1 else 0) + combined - 1
    budget = target - batching / size
    if budget <= 0:
        raise ValueError(
            f"the batching terms alone exceed 2^-{security_bits} over a "
            f"challenge set of 2^{math.log2(size):.1f} elements"
        )
    best: BasefoldParameters | None = None
    for log_k0 in range(min(max_k0.bit_length() - 1, code_vars - 1) + 1):
        k0 = 1 << log_k0
        d = code_vars - log_k0
        for c in inverse_rates:
            n0 = c * k0
            distance = foldable_relative_distance(
                k0, c, d, field_bits, security_bits, bound
            )
            if distance <= 0:
                continue
            gamma_0 = (2 * d / (size * budget)) ** (1 / 3)
            for gap in _GAPS:
                gamma = gamma_0 + gap
                if gamma >= 1:
                    continue
                delta = (1 - 2**-20) * min(
                    (distance + d * gamma) / 3,
                    _johnson(gamma, _johnson(gamma, distance)),
                )
                base = 1 - delta + gamma * d
                rest = budget - 2 * d / (gamma**3 * size)
                if not (0 < base < 1 and rest > 0):
                    continue

                def error(rep: int, d=d, gamma=gamma, delta=delta) -> float:
                    return basefold_soundness_error(
                        size, d, code_vars, rep, gamma, delta, claims, combined
                    )

                rep = max(1, math.ceil(math.log(rest) / math.log(base)))
                while rep < n0 and error(rep) > target:
                    rep += 1
                while rep > 1 and error(rep - 1) <= target:
                    rep -= 1
                if rep >= n0 or (hiding and 2 * rep > k0):
                    continue
                bits = _proof_bits(
                    element_bits,
                    digest_bits,
                    k0,
                    n0,
                    d,
                    rep,
                    num_vars,
                    claims,
                    polynomials,
                    hiding,
                )
                if best is None or bits < best.proof_bits:
                    best = BasefoldParameters(
                        k0=k0,
                        c=c,
                        d=d,
                        rep=rep,
                        schedule=(1,) * d,
                        distance=distance,
                        gamma=gamma,
                        delta=delta,
                        soundness_error=error(rep),
                        proof_bits=bits,
                        hiding=hiding,
                    )
    if best is None:
        raise ValueError(
            f"no basefold parameters reach 2^-{security_bits} for {num_vars} "
            f"variables with twists over 2^{field_bits:.1f} elements and "
            f"challenges from 2^{math.log2(size):.1f}"
            + (f", with k0 >= 2 rep and k0 <= {max_k0} for hiding" if hiding else "")
        )
    return best


def basefold_messages(
    domain: Field | RNSRing,
    sizes: Iterable[int],
    security_bits: int = 128,
    *,
    twist_field: str | None = None,
    **options,
) -> tuple[BasefoldMessages, list[BasefoldEval]]:
    """Oracle messages for tables of ``2^n`` entries over `domain`, for `n`
    in `sizes`, at soundness error ``2^-security_bits``, and the evaluation
    protocols of their schemes, which the caller registers for
    `Relation_Eval`.

    Each size gets the scheme and the query count `basefold_parameters`
    chooses for it (with `twist_field` and `options` passed on), over the
    general foldable code. The sizes below the smallest one that has
    parameters are sent as their entries (`BasefoldMessages` `sent`). An
    opening needs fewer queries than its base codeword has positions, which
    small tables do not allow. With `hiding`, the schemes are hiding, as a
    zero-knowledge run needs, and that run masks the entries of the sizes
    sent as they are.

    Raises `ValueError` when no size has parameters, giving
    `basefold_parameters`' reason for the largest, and when a size above
    one that has parameters has none.
    """
    sizes = sorted(set(sizes))
    chosen: dict[int, BasefoldParameters] = {}
    failures: dict[int, ValueError] = {}
    for n in sizes:
        try:
            chosen[n] = basefold_parameters(
                domain, n, security_bits, twist_field=twist_field, **options
            )
        except ValueError as error:
            failures[n] = error
    if not chosen:
        raise failures[sizes[-1]] if sizes else ValueError("no table sizes given")
    smallest = min(chosen)
    above = [n for n in failures if n > smallest]
    if above:
        raise failures[above[0]]
    schemes, evals = [], []
    for parameters in chosen.values():
        shape = (parameters.k0, parameters.c, parameters.d)
        if isinstance(domain, Field):
            code = (
                FieldFoldableRS(domain, *shape)
                if twist_field is None
                else FieldFoldableRS(domain, *shape, twist_field=twist_field)
            )
        else:
            code = FoldableRS(domain, *shape, twist_field=twist_field)
        scheme = Basefold(code, list(parameters.schedule), hiding=parameters.hiding)
        schemes.append(scheme)
        evals.append(BasefoldEval(scheme, rep=parameters.rep))
    return BasefoldMessages(schemes, sent=failures), evals


#: The regimes `whir_parameters` analyses a codeword in.
WHIR_REGIMES = ("unique", "johnson")


@dataclass(frozen=True)
class WhirParameters:
    """Parameters of a WHIR scheme and its evaluation protocol, for a
    security level.

    - ``Whir(domain, num_vars, inverse_rate, folding_parameters,
      num_out_of_domain_samples)`` is the scheme, and ``WhirEval(scheme,
      queries)`` the evaluation protocol.
    - `multiplicities` holds, for each codeword, None when it is analysed
      in unique decoding, else its multiplicity (`whir_proximity`).
    - `deltas` holds the proximity parameter of each codeword under that
      analysis.
    - `soundness_error` is `whir_soundness_error` of these parameters.
    - `proof_bits` is the expected size in bits of a proof on as many
      polynomials as the parameters were chosen for.

    `whir_parameters` returns them.
    """

    num_vars: int
    inverse_rate: int
    folding_parameters: tuple[int, ...]
    queries: tuple[int, ...]
    num_out_of_domain_samples: int
    multiplicities: tuple[int | None, ...]
    deltas: tuple[float, ...]
    soundness_error: float
    proof_bits: float

    @property
    def final_vars(self) -> int:
        """The number of variables of the polynomial sent at the end of a
        proof."""
        return self.num_vars - sum(self.folding_parameters)


def _whir_message_bits(
    element_bits: float,
    digest_bits: int,
    num_vars: int,
    folding_parameters: tuple[int, ...],
    queries: tuple[int, ...],
    num_out_of_domain_samples: int,
    polynomials: int = 1,
    table_element_bits: float | None = None,
) -> float:
    """Return the size in bits of the messages of one WHIR proof on
    `polynomials` committed polynomials, the multiproofs left out.

    They are three elements per sumcheck round, a root and the
    out-of-domain answers for every codeword after the committed ones, the
    final polynomial's table, and a column of `2^k` elements per query, from
    every commitment for the queries on the first codeword. Several
    polynomials add the reduction to a common point, which is `num_vars`
    more rounds and one value per polynomial, and the value of every
    polynomial at every commitment's out-of-domain points. The reduction
    sends nothing when all the claims are at one point; it is counted here.

    An element has `element_bits`, except those of the committed
    codewords' columns, which have `table_element_bits` when it is given.
    """
    later_codewords = len(folding_parameters) - 1
    first_columns, *later_columns = (
        count << k for count, k in zip(queries, folding_parameters, strict=True)
    )
    elements = (
        3 * sum(folding_parameters)
        + later_codewords * num_out_of_domain_samples
        + 2 ** (num_vars - sum(folding_parameters))
        + sum(later_columns)
    )
    if polynomials > 1:
        elements += 3 * num_vars + polynomials
        elements += polynomials**2 * num_out_of_domain_samples
    return (
        elements * element_bits
        + polynomials * first_columns * (table_element_bits or element_bits)
        + later_codewords * digest_bits
    )


def _whir_proof_bits(
    element_bits: float,
    digest_bits: int,
    num_vars: int,
    inverse_rate: int,
    folding_parameters: tuple[int, ...],
    queries: tuple[int, ...],
    num_out_of_domain_samples: int,
    polynomials: int = 1,
    table_element_bits: float | None = None,
) -> float:
    """Return the expected size in bits of one WHIR proof on `polynomials`
    committed polynomials: its messages (`_whir_message_bits`) and one
    multiproof of the queried columns per codeword
    (`_expected_multiproof_digests`), codeword `i` having ``inverse_rate *
    2^num_vars / 2^(i + k_i)`` columns. There are `polynomials` committed
    codewords, queried at the same positions, and one of each later one."""
    digests = 0.0
    for i, (count, k) in enumerate(zip(queries, folding_parameters, strict=True)):
        num_columns = (inverse_rate << num_vars) >> (i + k)
        codewords = polynomials if i == 0 else 1
        digests += codewords * _expected_multiproof_digests(
            num_columns.bit_length() - 1, count
        )
    return (
        _whir_message_bits(
            element_bits,
            digest_bits,
            num_vars,
            folding_parameters,
            queries,
            num_out_of_domain_samples,
            polynomials,
            table_element_bits=table_element_bits,
        )
        + digests * digest_bits
    )


def _whir_candidate(
    size: int,
    num_vars: int,
    inverse_rate: int,
    folding_parameters: tuple[int, ...],
    target: float,
    is_johnson_allowed: bool,
    claims: int,
    max_multiplicity: int,
    polynomials: int = 1,
) -> tuple | None:
    """Choose how to analyse each codeword of one shape, and its queries.

    Returns ``(queries, num_samples, multiplicities, deltas, error)`` with
    `error` at most `target`, or None when the shape cannot reach it.

    The terms that do not shrink with the queries are summed first
    (`_field_terms`), and the queries share equally what they leave of the
    target. A codeword is analysed up to the Johnson bound, when that is
    allowed, with the multiplicity of largest proximity parameter whose
    terms stay within ``target / (2 * iterations)``, and in unique decoding
    when none does. One more out-of-domain sample per codeword is tried,
    up to three, when the terms leave nothing.
    """
    iterations = len(folding_parameters)
    for num_samples in (1, 2, 3):
        multiplicities: list[int | None] = []
        deltas = []
        field_error = 0.0
        if polynomials > 1:
            field_error = _bundle_terms(
                float(size), num_vars, inverse_rate, claims, polynomials, num_samples
            )
        variables_left = num_vars
        for i, k in enumerate(folding_parameters):
            length = (inverse_rate << num_vars) >> i
            rate = 2.0**variables_left / length
            # The claims combined into this codeword's constraint: at most
            # one per column of the codeword before it, and the samples.
            if i > 0:
                combined = 2 * (length >> k) + num_samples
            elif polynomials == 1:
                combined = claims + num_samples - 1
            else:
                combined = polynomials * num_samples
            chosen: int | None = None
            terms = _field_terms(
                float(size), length, variables_left, k, None, combined, num_samples
            )
            unique_delta, _ = whir_proximity(rate, None)
            # The proximity parameter grows with the multiplicity, so the
            # largest multiplicity that fits is the best.
            # A codeword that several commitments are combined into is
            # counted in unique decoding only.
            is_johnson_codeword = is_johnson_allowed and (i > 0 or polynomials == 1)
            for multiplicity in (
                range(max_multiplicity, 2, -1) if is_johnson_codeword else ()
            ):
                if whir_proximity(rate, multiplicity)[0] <= unique_delta:
                    break
                with_multiplicity = _field_terms(
                    float(size),
                    length,
                    variables_left,
                    k,
                    multiplicity,
                    combined,
                    num_samples,
                )
                if with_multiplicity <= target / (2 * iterations):
                    chosen, terms = multiplicity, with_multiplicity
                    break
            multiplicities.append(chosen)
            deltas.append(whir_proximity(rate, chosen)[0])
            field_error += terms
            variables_left -= k
        if field_error >= target:
            continue
        share = (target - field_error) / iterations
        queries = []
        for i, (delta, k) in enumerate(zip(deltas, folding_parameters, strict=True)):
            num_columns = (inverse_rate << num_vars) >> (i + k)
            queries.append(math.ceil(math.log(share) / math.log(1 - delta)))
            if queries[-1] > num_columns:
                return None
        error = whir_soundness_error(
            size,
            num_vars,
            inverse_rate,
            folding_parameters,
            queries,
            multiplicities,
            claims,
            num_samples,
            polynomials,
        )
        if error <= target:
            return (
                tuple(queries),
                num_samples,
                tuple(multiplicities),
                tuple(deltas),
                error,
            )
    return None


def whir_parameters(
    domain: Field,
    num_vars: int,
    security_bits: int = 128,
    *,
    regime: str = "unique",
    claims: int = 1,
    polynomials: int = 1,
    inverse_rates: tuple[int, ...] | None = None,
    max_final_vars: int = 8,
    max_multiplicity: int = 100,
    digest_bits: int = 8 * DIGEST_LEN,
    challenge_domain: Field | None = None,
) -> WhirParameters:
    """Choose WHIR parameters for committing to polynomials in `num_vars`
    variables over `domain` and proving `claims` evaluation claims on
    `polynomials` of them in one run, with soundness error at most
    ``2^-security_bits``.

    Returns the `WhirParameters` with the smallest expected proof among
    the shapes searched: every inverse rate of `inverse_rates`, with the
    same folding parameter `k` from 2 to 6 in every iteration, and as many
    iterations as leave a final polynomial of at most `max_final_vars`
    variables. A shape is kept when the field has the root of unity its
    committed codeword needs. For example, over a 208-bit field with
    2-adicity 20 and for 16 variables, the default regime chooses rate
    1/4, ``folding_parameters = (3, 3, 3)`` and ``queries = (192, 143,
    133)``.

    `regime` says what the analysis may use:

    - ``"unique"``, the default: every codeword within the unique decoding
      radius. Every bound is one of [ACFY24b].
    - ``"johnson"``: each codeword up to the Johnson bound where the field
      is large enough for it, and in unique decoding otherwise. Fewer
      queries and about half the proof, on the agreement theorem of
      [BCGM25], which [ACFY24b] conjectures and does not prove. The
      multiplicity of each codeword, at most
      `max_multiplicity`, is the one with the largest proximity parameter
      that fits. With several polynomials the committed codewords stay in
      unique decoding.

    The error is `whir_soundness_error`, the sum over the rounds of the
    interactive protocol, held below the target: the terms that depend on
    the field's size are summed, and the queries get what is left.

    A lower rate shortens the proof and makes the commit's transform longer
    in proportion. In unique decoding the rates below 1/4 save only a few
    percent of the proof, so they are not tried unless `inverse_rates`
    names them.

    Raises ``ValueError`` when the field lacks the root of unity of every
    shape searched, and when no shape reaches the target. No regime
    reaches the target over a field of fewer than about ``security_bits +
    20`` bits. The Johnson regime does better than unique decoding over
    fields of about ``security_bits + 70`` bits and more.

    :param domain: The field of the tables.
    :param num_vars: The number of variables of a committed polynomial, at
        least 2.
    :param security_bits: The target: a soundness error of at most
        ``2^-security_bits``.
    :param regime: ``"unique"`` or ``"johnson"``, as above.
    :param claims: The number of evaluation claims one run proves.
    :param polynomials: The number of committed polynomials those claims
        are on, at most `claims`.
    :param inverse_rates: The inverse rates of the committed codeword to
        try, powers of two. By default ``(2, 4)`` in the unique decoding
        regime and ``(2, 4, 8, 16)`` in the Johnson regime.
    :param max_final_vars: The most variables the polynomial sent at the
        end of a proof may have.
    :param max_multiplicity: The largest multiplicity tried in the Johnson
        regime.
    :param digest_bits: The size of a Merkle digest, for the proof size.
    :param challenge_domain: The field the challenges are drawn in,
        `domain` by default. With an extension of a prime field `domain`
        (`Whir` says which are supported), the error is counted in the
        extension, the root of unity is looked for in `domain`, and the
        columns of the committed codewords are counted at the size of an
        element of `domain`.

    [ACFY24b] Arnon, Chiesa, Fenzi, Yogev. WHIR: Reed-Solomon Proximity
    Testing with Super-Fast Verification. EUROCRYPT 2025.
    [BCGM25] Bordage, Chiesa, Guan, Manzur. All Polynomial Generators
    Preserve Distance with Mutual Correlated Agreement. CCC 2026. ePrint
    2025/2051.
    """
    if regime not in WHIR_REGIMES:
        raise ValueError(f"regime must be one of {WHIR_REGIMES}, got {regime!r}")
    if inverse_rates is None:
        inverse_rates = (2, 4) if regime == "unique" else (2, 4, 8, 16)
    challenge_domain = _challenge_field(domain, challenge_domain)
    if num_vars < 2 or polynomials < 1 or claims < polynomials:
        raise ValueError(
            "num_vars must be at least 2, and a run has at least one polynomial "
            "and one claim per polynomial"
        )
    size = challenge_domain.exceptional_set_size
    element_bits = _element_bits(challenge_domain)
    target = 2.0**-security_bits
    best: WhirParameters | None = None
    has_root = False
    for inverse_rate in inverse_rates:
        if inverse_rate < 1 or inverse_rate & (inverse_rate - 1):
            raise ValueError(f"an inverse rate is a power of two, got {inverse_rate}")
        for k in range(2, 7):
            num_columns = (inverse_rate << num_vars) >> k
            if k > num_vars or (domain.order - 1) % (2 * num_columns):
                continue
            has_root = True
            for iterations in range(1, num_vars // k + 1):
                folding_parameters = (k,) * iterations
                if num_vars - k * iterations > max_final_vars:
                    continue
                candidate = _whir_candidate(
                    size,
                    num_vars,
                    inverse_rate,
                    folding_parameters,
                    target,
                    regime == "johnson",
                    claims,
                    max_multiplicity,
                    polynomials,
                )
                if candidate is None:
                    continue
                queries, num_samples, multiplicities, deltas, error = candidate
                bits = _whir_proof_bits(
                    element_bits,
                    digest_bits,
                    num_vars,
                    inverse_rate,
                    folding_parameters,
                    queries,
                    num_samples,
                    polynomials,
                    table_element_bits=_element_bits(domain),
                )
                if best is None or bits < best.proof_bits:
                    best = WhirParameters(
                        num_vars,
                        inverse_rate,
                        folding_parameters,
                        queries,
                        num_samples,
                        multiplicities,
                        deltas,
                        error,
                        bits,
                    )
    if not has_root:
        raise ValueError(
            f"the field has no root of unity for a codeword of {num_vars} "
            f"variables at inverse rates {inverse_rates}"
        )
    if best is None:
        raise ValueError(
            f"no whir parameters reach 2^-{security_bits} for {num_vars} "
            f"variables with challenges from 2^{math.log2(size):.1f} elements"
        )
    return best


def whir_messages(
    domain: Field,
    sizes: Iterable[int],
    security_bits: int = 128,
    **options,
) -> tuple[WhirMessages, list[WhirEval]]:
    """Build oracle messages compiled with WHIR for tables of ``2^n``
    entries over `domain`, for `n` in `sizes`, at soundness error
    ``2^-security_bits``.

    Returns the `WhirMessages` and the evaluation protocols of its schemes,
    which the caller registers for `Relation_Eval`. Each size gets the
    scheme and the queries that `whir_parameters` chooses for it, with
    `options` passed on; give ``claims`` and ``polynomials`` for the
    largest bundle a run opens under one scheme. The sizes below the
    smallest one that has parameters are sent as their entries.

    Raises ``ValueError`` in two cases: when no size has parameters, with
    `whir_parameters`' reason for the largest size; and when some size has
    none although a smaller size has some.
    """
    sizes = sorted(set(sizes))
    chosen: dict[int, WhirParameters] = {}
    failures: dict[int, ValueError] = {}
    for n in sizes:
        try:
            chosen[n] = whir_parameters(domain, n, security_bits, **options)
        except ValueError as error:
            failures[n] = error
    if not chosen:
        raise failures[sizes[-1]] if sizes else ValueError("no table sizes given")
    above = [n for n in failures if n > min(chosen)]
    if above:
        raise failures[above[0]]
    schemes, evals = [], []
    for parameters in chosen.values():
        scheme = Whir(
            domain,
            parameters.num_vars,
            parameters.inverse_rate,
            parameters.folding_parameters,
            parameters.num_out_of_domain_samples,
            options.get("challenge_domain"),
        )
        schemes.append(scheme)
        evals.append(WhirEval(scheme, parameters.queries))
    return WhirMessages(schemes, sent=tuple(failures)), evals
