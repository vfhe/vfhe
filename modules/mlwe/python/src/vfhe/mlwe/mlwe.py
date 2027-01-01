# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
import math
import operator
from typing import TYPE_CHECKING, Any, TypeVar, cast

from vfhe.arith import (
    ArithParent,
    Capability,
    IntegerMatrix,
    Polynomial,
    PolynomialMatrix,
    RNSPolynomial,
    RNSRing,
    SubringMatrix,
    domain_of,
    repr,
)
from vfhe.arith.ring_matrix import block_sizes
from vfhe.crypto import SEED_BYTES, entropy
from vfhe.stats import Distribution, UniformTernary
from vfhe.util.bindings import ffi, lib
from vfhe.util.parallel import local_num_threads

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vfhe.arith.impl.rns.polynomial import RingParameters

    from .lwe import LWE, LWE_Key


# Ciphertext operations preserve the concrete ciphertext class of their input
# (e.g. a CKKS_Ciphertext stays a CKKS_Ciphertext); see MLWE.new_like.
CtT = TypeVar("CtT", bound="MLWE")


@dataclasses.dataclass(frozen=True)
class GadgetParams:
    """How a gadget product decomposes an element, which is what its keys are
    generated for.

    ``log_base`` ``None`` is the RNS gadget: one digit per prime, the residue,
    or with ``primes_per_digit`` ``a`` one per group of ``a`` primes, the value
    modulo their product. ``log_base`` ``w`` is the radix gadget: each residue
    split into base-``2^w`` digits, of which the top ``digits`` are kept (all
    by default). Keeping fewer than a prime has is the approximate
    decomposition, over one prime only; see :meth:`MLWE_Scheme.gadget_scalars`.
    Whether the digits are balanced (``balanced``) is not here: keys do not
    depend on it.
    """

    log_base: int | None = None
    digits: int | None = None
    primes_per_digit: int = 1

    def __post_init__(self) -> None:
        if self.log_base is not None and self.log_base < 1:
            raise ValueError("log_base must be at least 1, or None for the RNS gadget")
        if self.digits is not None:
            if self.log_base is None:
                raise ValueError("a number of digits needs the radix gadget")
            if self.digits < 1:
                raise ValueError("at least one digit must be kept")
        if self.primes_per_digit < 1:
            raise ValueError("a digit covers at least one prime")
        if self.primes_per_digit > 1 and self.log_base is not None:
            raise ValueError("primes are grouped for the RNS gadget only")

    def native(self, balanced: bool = True):
        """The parameters as the native products take them (a
        ``GadgetParams *``), with balanced digits if ``balanced``."""
        return ffi.new(
            "GadgetParams *",
            {
                "log_base": self.log_base or 0,
                "digits": self.digits or 0,
                "primes_per_digit": self.primes_per_digit,
                "balanced": balanced,
            },
        )


class LibMLWE:
    def __init__(self) -> None:
        self.lib = lib


lib_rlwe = LibMLWE()


@dataclasses.dataclass(frozen=True)
class SchemeParameters:
    """What makes two schemes the same: their class, their chain of rings, the
    special rings, the module rank, and ``extra``, a subclass's own parameters
    in its order. Keys and ciphertexts depend on these and on nothing else the
    scheme holds."""

    kind: type
    rings: tuple[RingParameters, ...]
    special_rings: tuple[RingParameters, ...]
    rank: int
    extra: tuple = ()


class MLWE_Scheme:
    """A leveled Module-LWE scheme over a chain of `RNSRing` levels: key
    generation, encryption and linear decryption, multiplication and
    relinearization, key switching, automorphisms and traces."""

    # Concrete ciphertext class this scheme allocates when it has no input
    # ciphertext to derive the type from (see :meth:`sample`). Subclasses set it
    # to their own ciphertext class, which takes MLWE's ``obj`` argument (see
    # :meth:`sample_batch`); operations that transform an existing ciphertext
    # use ``MLWE.new_like`` instead. Bound after MLWE is defined.
    ciphertext_type: type[MLWE]
    #: Whether `sample` draws masks from fresh seeds by default (`MLWE.seed`).
    seeded_encryption: bool = True

    def __init__(
        self,
        rings: list[RNSRing] | RNSRing,
        special_primes: int = 0,
        special_rings: list[RNSRing] | None = None,
        max_lvl: int | None = None,
        module_rank: int = 1,
        balanced: bool = True,
    ) -> None:
        """Create a leveled scheme in one of two initialization modes.

        - Single ``RNSRing``: the level chain is derived automatically by dropping the top prime one at a time. ``special_primes`` reserves that many top
          primes as the special (key-switching) primes, and ``max_lvl`` caps the
          number of levels, by default every one down to a single prime.
        - List of ``RNSRing``: the levels are given explicitly. ``rings[i]`` is
          level ``i`` and ``special_rings[i]`` its special-prime-extended ring
          (required when ``special_primes > 0``; defaults to ``rings``
          otherwise). This allows non-nested level rings, e.g. for rational
          rescaling.

        ``balanced`` decomposes against the RNS gadget into centered digits, in
        ``(-p_j/2, p_j/2]``, rather than into residues in ``[0, p_j)``, and
        against the radix gadget into balanced base-``2^w`` digits of the
        centered residue, rather than into the residue's unsigned digits
        (``w = 1`` always takes the unsigned ones, which are no larger). The
        balanced digits are in ``[-2^(w-1), 2^(w-1))``, except the top one,
        which carries what the others leave and is in ``[-2^(w-1), 2^(w-1)]``. The keys are the same either way,
        and the balanced digits add about one bit less noise standard deviation
        at the same cost. The key-switch keys the scheme generates carry the
        choice, and :class:`MGSW_Scheme` follows it.
        """
        first = rings if isinstance(rings, ArithParent) else rings[0]
        first.require(Capability.QUOTIENT_POLY_RING | Capability.TOWER)

        if isinstance(rings, RNSRing):
            levels = len(rings.primes) - special_primes
            if special_primes < 0 or levels < 1:
                raise ValueError(
                    f"{special_primes} special primes leave no level in a ring "
                    f"of {len(rings.primes)} primes"
                )
            max_lvl = max_lvl if max_lvl is not None else levels
            if not 1 <= max_lvl <= levels:
                raise ValueError(
                    f"max_lvl must be between 1 and {levels}, the levels a ring "
                    f"of {len(rings.primes)} primes has with {special_primes} "
                    "special primes"
                )
            if special_primes == 0:
                self.rings = [
                    rings.quotient_ring(ell=rings.ell - i) for i in range(max_lvl)
                ]
                self.special_rings = self.rings
            else:
                self.rings = [
                    rings.quotient_ring(ell=rings.ell - i)
                    for i in range(special_primes, special_primes + max_lvl)
                ]
                # The special primes are the ones the level chain drops, so
                # take them from the full ring's mask rather than from a prime
                # count: bits in a mask are indices into the shared RNS base,
                # which only start at 0 for the first ring built over it.
                special_mask = rings.mask & ~self.rings[0].mask
                self.special_rings = [
                    rings.quotient_ring(mask=self.rings[i].mask | special_mask)
                    for i in range(len(self.rings))
                ]
        else:
            # Explicit per-level rings: use the provided chain directly, with
            # special_rings[i] aligned to level i (defaults to rings when there
            # are no special primes).
            max_lvl = max_lvl if max_lvl is not None else len(rings)
            if special_rings is None:
                special_rings = rings
            self.rings = [rings[i] for i in range(max_lvl)]
            self.special_rings = [special_rings[i] for i in range(max_lvl)]

        self.r = module_rank
        self.balanced = balanced
        self.N = self.rings[0].N
        self.ell = len(self.rings)
        self.max_lvl = max_lvl
        self.tmp = Polynomial(self.rings[0])
        self.rlk: MLWE_Set | list | None = None

    @property
    def parameters(self) -> SchemeParameters:
        """What this scheme is, for equality and for matching a stored scheme to a live one."""
        return SchemeParameters(
            type(self),
            tuple(r.parameters for r in self.rings),
            tuple(r.parameters for r in self.special_rings),
            self.r,
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MLWE_Scheme) and self.parameters == other.parameters

    def __hash__(self) -> int:
        return hash(self.parameters)

    @property
    def ring(self) -> RNSRing:
        return self.rings[0]

    @property
    def extended_rank(self) -> int:
        """Rank of the extended (not-yet-relinearized) product of two samples.

        The product lives in the symmetric square of the ciphertext module:
        ``r*(r+1)/2`` quadratic components plus r linear ones (2 at rank 1). See
        :meth:`tensor_product`.
        """
        return self.r * (self.r + 3) // 2

    @property
    def special_primes(self) -> int:
        if self.special_rings and self.rings:
            return self.special_rings[0].ell - self.rings[0].ell
        return 0

    def level_of_ring(self, ring: RNSRing, strict: bool = True) -> int:
        """Return the level index of ``ring`` in ``self.rings``.

        Rings are identified by their RNS ``mask`` (their prime set), so an
        on-the-fly quotient with the same primes as a scheme level still
        resolves to that level. A ring outside ``self.rings`` (e.g. a
        special/extended ring) raises when ``strict`` is set, or resolves to the
        sentinel level ``-1`` when ``strict`` is ``False``.
        """
        for lvl, r in enumerate(self.rings):
            if r.mask == ring.mask:
                return lvl
        if strict:
            raise ValueError(
                "ring is not one of the scheme's levels (e.g. a special/extended "
                "ring); pass lvl explicitly"
            )
        return -1

    def key_gen(
        self,
        error_distribution: Distribution,
        secret_distribution: Distribution | None = None,
    ) -> MLWE_Key:
        """Generate a secret key.

        The key is ``r`` polynomials of ``N`` coefficients each. The
        coefficients are independent samples of ``secret_distribution``. For
        a key with a fixed number of non-zero coefficients, see
        :meth:`key_gen_sparse`.

        For example, ``scheme.key_gen(DiscreteGaussian(3.2))`` gives a key
        with uniform ternary coefficients and discrete Gaussian noise.
        ``scheme.key_gen(CenteredBinomial(21), CenteredBinomial(2))`` takes
        both distributions explicitly. Raises ``TypeError`` when an argument
        is not a `vfhe.stats.Distribution`.

        :param error_distribution: the distribution of the noise in the
            encryptions made with the key.
        :param secret_distribution: the distribution of the key's
            coefficients. The default is ``UniformTernary()``, uniform in
            ``{-1, 0, 1}``.
        """
        if secret_distribution is None:
            secret_distribution = UniformTernary()
        if not isinstance(secret_distribution, Distribution):
            raise TypeError(
                "the secret distribution is a vfhe.stats distribution, got "
                f"{secret_distribution!r}"
            )
        values = secret_distribution.sample(self.N * self.r)
        key = [values[i * self.N : (i + 1) * self.N] for i in range(self.r)]
        return MLWE_Key(key, error_distribution, self)

    def key_gen_sparse(self, h, error_distribution, ternary=True):
        if self.N * self.r < h:
            raise ValueError("failed: self.N * self.r < h")
        key = [[0] * self.N for _ in range(self.r)]
        crt_h = 0
        sign = 1
        while crt_h < h:
            rnd = entropy.below(self.N * self.r)
            if key[rnd // self.N][rnd % self.N]:
                continue
            key[rnd // self.N][rnd % self.N] = sign
            if ternary:
                sign *= -1
            crt_h += 1
        return MLWE_Key(key, error_distribution, self)

    def gadget_scalars(
        self,
        lvl: int,
        gadget_params: GadgetParams | None = None,
        ring: RNSRing | None = None,
        primes: int | None = None,
    ) -> list[list[int]]:
        """The gadget a key at ``lvl`` must be generated against.

        One entry per gadget element, each a per-prime scaling vector to
        multiply a key polynomial by (zero in every slot but one, or but a
        group's, so the product is that multiple of the slots' CRT
        idempotent).

        The default gadget is the RNS one: element ``i`` is ``P * e_i``, one
        per prime, and a key switch decomposes an element into its residues.
        With the radix gadget, ``gadget_params.log_base`` ``w``, each of those
        splits into
        ``ceil(log2(p_i) / w)`` elements ``P * 2^(w*k) * e_i`` and the key
        switch decomposes each residue into base-``2^w`` digits, so every
        product it accumulates is bounded by ``2^w`` instead of by the prime.
        That is what makes key-switching usable without special primes, at
        ``ceil(log2(p_i) / w)`` times the keys and the work. ``w`` must be
        below the bit size of every prime of the key's ring.

        With ``gadget_params.primes_per_digit`` ``a`` (RNS gadget only), the
        primes form groups of ``a`` (the last may be smaller) and element ``J``
        is ``P * e_J``, the idempotent of group ``J``: a key switch decomposes
        an element into its values modulo each group's product ``Q_J``, lifted
        by the fast base conversion, about ``a`` times fewer keys and products.
        A digit is then
        up to about ``a * Q_J / 2``, which ``P`` must make up for: the key
        switch's noise is about ``Q_J / P`` times the error of the keys,
        scaled as for the per-prime gadget. Nothing checks that ``P`` does.

        The key ring is level ``lvl``'s special ring and every one of its
        primes carries a gadget element; ``ring`` and ``primes`` override that,
        for a key that lives in a fixed ring while the ciphertexts it consumes
        descend (MGSW).

        The elements are ordered as the key switch consumes them: by the base
        index of their prime, ascending, over the primes of level ``lvl``'s
        ring, then the primes it does not carry (the special ones). That is
        not ``ring.primes`` order unless the ring's prime indices ascend.
        Groups follow the same order, the level's primes and the others
        grouped apart.

        ``gadget_params.digits`` keeps only the top ``digits`` digits of every
        residue (all of them by default). Keeping fewer than a prime has is the
        approximate gadget decomposition: a residue is rounded to a multiple
        of ``2^(w * dropped)``, ``dropped`` the digits left out, which adds at
        most half of that times the key. It needs a level over one prime when
        the level's primes lose digits -- over several, the error would be
        multiplied by a CRT idempotent, which is not small.
        """
        ring = ring if ring is not None else self.special_rings[lvl]
        primes = primes if primes is not None else ring.ell
        params = gadget_params if gadget_params is not None else GadgetParams()
        radix_log_base, digits = params.log_base, params.digits
        if radix_log_base:
            # A digit is broadcast to every prime of the key's ring unreduced,
            # so it has to fit in the smallest of them.
            smallest = min(ring.primes[: ring.ell])
            if (1 << radix_log_base) > smallest:
                raise ValueError(
                    f"log_base {radix_log_base} does not fit the ring's "
                    f"smallest prime ({smallest.bit_length()} bits)"
                )
        scale = ring.modulus_ratio(self.rings[lvl])
        source = self.rings[lvl].mask
        indices = ring.prime_indices
        scalars = []
        for group in self._gadget_groups(lvl, ring, primes, params.primes_per_digit):
            if len(group) > 1:
                scalars.append(
                    [
                        scale % prime if i in group else 0
                        for i, prime in enumerate(ring.primes[: ring.ell])
                    ]
                )
                continue
            i = group[0]
            prime = ring.primes[i]
            every = (
                lib_rlwe.lib.gadget_radix_digits(prime, radix_log_base)
                if radix_log_base
                else 1
            )
            kept = every if digits is None else min(digits, every)
            if kept < every and (source >> indices[i]) & 1 and self.rings[lvl].ell != 1:
                raise ValueError(
                    "keeping fewer digits than a prime has needs a level over one "
                    "prime: over several, the rounding error is multiplied by a "
                    "CRT idempotent"
                )
            for k in range(every - kept, every):
                factor = scale << (radix_log_base * k) if radix_log_base else scale
                scalars.append([0] * i + [factor % prime] + [0] * (ring.ell - 1 - i))
        return scalars

    def _gadget_groups(
        self, lvl: int, ring: RNSRing, primes: int, per_digit: int
    ) -> list[list[int]]:
        """The positions in ``ring`` of ``primes`` of its primes, grouped
        ``per_digit`` at a time in the order of :meth:`gadget_scalars`: the
        primes of level ``lvl`` by ascending base index, then the others, and
        the first ``primes`` of that order kept, wherever they sit in ``ring``."""
        source = self.rings[lvl].mask
        indices = ring.prime_indices
        order = sorted(
            range(ring.ell),
            key=lambda i: (not (source >> indices[i]) & 1, indices[i]),
        )[:primes]
        parts = (
            [i for i in order if (source >> indices[i]) & 1],
            [i for i in order if not (source >> indices[i]) & 1],
        )
        return [
            part[start : start + per_digit]
            for part in parts
            for start in range(0, len(part), per_digit)
        ]

    def _gen_ksk_components(
        self,
        key_out: MLWE_Key,
        key_poly: list[RNSPolynomial],
        lvl: int,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
        hybrid: bool = True,
    ) -> list[list[MLWE]]:
        """Sample the gadget ciphertexts for one key-switch key per key poly.

        Returns the raw component lists (before wrapping in an ``MLWE_Set``) so
        callers such as relinearization can interleave NULL pass-through slots.
        Every component is drawn in one :meth:`sample_scaled` batch.
        """
        if self != key_out.scheme:
            raise ValueError("Scheme mismatch")
        if lvl is None:
            raise ValueError("Level must be specified")
        key_ring = self.special_rings[lvl] if hybrid else self.rings[lvl]
        scalars = self.gadget_scalars(lvl, gadget_params, ring=key_ring)
        key_out_special = MLWE_Key(
            key_out.key, key_out.error_distribution, self, ring=key_ring
        )
        msgs = [
            poly_j
            if poly_j.ring == key_ring
            else Polynomial(key_ring).from_bigint_array(
                poly_j.get_polynomial(signed=True)
            )
            for poly_j in key_poly
        ]
        samples = self.sample_scaled(
            msgs, scalars, key_out_special, lvl, n_threads=n_threads
        )
        width = len(scalars)
        return [samples[j * width : (j + 1) * width] for j in range(len(msgs))]

    def _gen_ksk_sets(
        self,
        key_out: MLWE_Key,
        key_polys: list[list[RNSPolynomial]],
        lvl: int,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
        hybrid: bool = True,
    ) -> list[MLWE_Set]:
        """One key-switch key per entry of ``key_polys``, at ``lvl``, all drawn
        in one batch so that a set of small keys still fills the threads."""
        flat = [poly for polys in key_polys for poly in polys]
        components = self._gen_ksk_components(
            key_out,
            flat,
            lvl,
            gadget_params,
            n_threads=n_threads,
            hybrid=hybrid,
        )
        sets, start = [], 0
        for polys in key_polys:
            sets.append(
                MLWE_Set(
                    components[start : start + len(polys)],
                    gadget_params,
                    self.balanced,
                )
            )
            start += len(polys)
        return sets

    def gen_ksk_for_level(
        self,
        key_out: MLWE_Key,
        key_in: MLWE_Key | list[RNSPolynomial],
        lvl: int,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
        hybrid: bool = True,
    ):
        key_poly = key_in if isinstance(key_in, list) else key_in.poly
        (ksk,) = self._gen_ksk_sets(
            key_out,
            [key_poly],
            lvl,
            gadget_params,
            n_threads=n_threads,
            hybrid=hybrid,
        )
        return ksk

    def gen_rlk_for_level(
        self,
        key_out: MLWE_Key,
        quad_polys: list[RNSPolynomial],
        lvl: int,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
    ):
        # One real key-switch key per quadratic component (r*(r+1)/2 of them),
        # followed by r NULL slots for the linear components, which keep the
        # target key and are copied through by the key-switch.
        components = self._gen_ksk_components(
            key_out,
            quad_polys,
            lvl,
            gadget_params,
            n_threads,
        )
        return MLWE_Set(
            components + [None] * self.r,
            gadget_params,
            self.balanced,
        )

    def quadratic_key_polys(self, key: MLWE_Key) -> list[RNSPolynomial]:
        """The quadratic key terms of the tensored product, in slot order.

        These are ``-(s_i * s_j)`` for every pair ``i <= j`` in lexicographic
        order -- the extended key that :meth:`tensor_product`'s quadratic slots
        decrypt under (see that method for the layout). For rank 1 this is just
        ``[-(s_0 * s_0)]``.
        """
        return [
            -(key.poly[i] * key.poly[j])
            for i in range(self.r)
            for j in range(i, self.r)
        ]

    def gen_rlk(
        self,
        key_out: MLWE_Key,
        quad_polys: MLWE_Key | list[RNSPolynomial],
        lvl: int | None = None,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
    ):
        """Relinearization key for the rank-r product.

        ``quad_polys`` holds the ``r*(r+1)/2`` quadratic key terms in the slot
        order of :meth:`tensor_product` (e.g. ``[-(s_0 * s_0)]`` for rank 1);
        pass the :class:`MLWE_Key` itself to have them derived by
        :meth:`quadratic_key_polys`. The resulting key-switch set has these real
        keys plus r NULL slots for the linear components, consumed by
        :meth:`relinearize`/:meth:`multiply`.

        ``gadget_params`` chooses the gadget (the RNS one by default); see
        :class:`GadgetParams` and :meth:`gadget_scalars`.
        """
        quad_polys = (
            quad_polys
            if isinstance(quad_polys, list)
            else self.quadratic_key_polys(quad_polys)
        )
        if len(quad_polys) != self.r * (self.r + 1) // 2:
            raise ValueError("expected one quadratic key per pair of key components")
        levels = range(len(self.rings)) if lvl is None else [lvl]
        keys = [
            self.gen_rlk_for_level(
                key_out,
                quad_polys,
                level,
                gadget_params,
                n_threads,
            )
            for level in levels
        ]
        return keys if lvl is None else keys[0]

    def gen_ksk(
        self,
        key_out: MLWE_Key,
        key_in: MLWE_Key | list[RNSPolynomial],
        lvl: int | None = None,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
        hybrid: bool = True,
    ):
        """Key-switch key from ``key_in`` to ``key_out``, for one level or all.

        ``gadget_params`` chooses the gadget (the RNS one by default); see
        :class:`GadgetParams` and :meth:`gadget_scalars`. The gadget is fixed here, travels
        with the key, and is what :meth:`keyswitch` decomposes against.

        By default the key lives in the level's special ring, and a key switch
        divides its products by the special primes. With ``hybrid=False`` it
        lives in the level's own ring and nothing is divided (a BV key switch),
        for a ``key_out`` that must only be used at that modulus, such as a
        sparse key. Its noise grows with the gadget's digits, so pair it with a
        small radix. Without special primes the two are the same.
        """
        key_poly = key_in if isinstance(key_in, list) else key_in.poly
        if self != key_out.scheme:
            raise ValueError("Scheme mismatch")
        levels = range(len(self.rings)) if lvl is None else [lvl]
        keys = [
            self.gen_ksk_for_level(
                key_out,
                key_poly,
                level,
                gadget_params,
                n_threads=n_threads,
                hybrid=hybrid,
            )
            for level in levels
        ]
        return keys if lvl is None else keys[0]

    def gen_ksk_automorphism(
        self,
        key_out: MLWE_Key,
        key_in: MLWE_Key,
        g: int,
        lvl: int | None = None,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
    ):
        key_perm = [i.automorphism(g) for i in key_in.poly]
        return self.gen_ksk(
            key_out,
            key_perm,
            lvl,
            gadget_params,
            n_threads,
        )

    def gen_ksk_automorphism_set(
        self,
        key_out: MLWE_Key,
        key_in: MLWE_Key,
        generators: list[int],
        lvl: int | None = None,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
    ):
        """One automorphism key per generator, shaped as
        :meth:`gen_ksk_automorphism` returns it. The keys of a level are drawn
        in one batch, which is what lets many small keys use the threads."""
        key_perms = [[p.automorphism(g) for p in key_in.poly] for g in generators]
        if lvl is not None:
            return self._gen_ksk_sets(
                key_out,
                key_perms,
                lvl,
                gadget_params,
                n_threads,
            )
        leveled = [
            self._gen_ksk_sets(
                key_out,
                key_perms,
                level,
                gadget_params,
                n_threads,
            )
            for level in range(len(self.rings))
        ]
        return [[sets[i] for sets in leveled] for i in range(len(generators))]

    def keyswitch(
        self, c: CtT, ksk: MLWE_Set | list[MLWE_Set], n_threads: int = 0
    ) -> CtT:
        ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[c.lvl]
        out = c.new_like(lvl=c.lvl, ring=self.rings[c.lvl])
        with local_num_threads(n_threads):
            c.to_coeff()
            lib_rlwe.lib.mlwe_RNSc_GHS_hybrid_keyswitch(out.obj, c.obj, ksk.obj, c.lvl)
        out.repr = repr.coeff
        return out

    def keyswitch_batch(
        self,
        cts: Sequence[CtT],
        ksk: MLWE_Set | list[MLWE_Set],
        n_threads: int = 0,
    ) -> list[CtT]:
        """:meth:`keyswitch` of each ciphertext with one key, in one native call.

        The ciphertexts must share one ring and level, and the key have one
        component per mask component of theirs. A ciphertext may appear several
        times. They are left in the coefficient domain, as :meth:`keyswitch`
        leaves its input.
        """
        if not cts:
            return []
        lvl, ring = cts[0].lvl, cts[0].ring
        if any(c.lvl != lvl or c.ring != ring for c in cts):
            raise ValueError("the ciphertexts must share one ring and level")
        ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[lvl]
        if any(c.r != len(ksk.mlwe) for c in cts):
            raise ValueError("the key needs one component per mask component")
        # The native call converts its inputs in place, which is only safe for
        # one used once in it; the others are converted here.
        uses = collections.Counter(map(id, cts))
        for c in cts:
            if uses[id(c)] > 1:
                c.to_coeff()
        return self._keyswitch_batch(cts, ksk, n_threads)

    def _keyswitch_batch(
        self, cts: Sequence[CtT], ksk: MLWE_Set, n_threads: int
    ) -> list[CtT]:
        """The native call of :meth:`keyswitch_batch` and
        :meth:`relinearize_batch`, which check the inputs."""
        lvl = cts[0].lvl
        outs = [c.new_like(lvl=lvl, ring=self.rings[lvl]) for c in cts]
        lib_rlwe.lib.mlwe_RNSc_GHS_hybrid_keyswitch_batch(
            ffi.new("void *[]", [out.obj for out in outs]),
            ffi.new("void *[]", [c.obj for c in cts]),
            ksk.obj,
            len(cts),
            n_threads,
        )
        for c in (*cts, *outs):
            c.repr = repr.coeff
        return outs

    def gen_ksk_trace(
        self,
        key_out: MLWE_Key,
        key_in: MLWE_Key,
        gens: list[int] | None = None,
        lvl: int | None = None,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
    ):
        log_N = int(math.log2(self.N))
        gens = (
            gens
            if gens is not None
            else [(1 << (log_N - i + 1)) + 1 for i in range(1, log_N + 1)]
        )
        result = self.gen_ksk_automorphism_set(
            key_out,
            key_in,
            gens,
            lvl,
            gadget_params,
            n_threads,
        )
        # The lvl argument decides which shape gen_ksk_automorphism returned.
        if lvl is not None:
            return MLWE_Set().flatten_array(cast("list[MLWE_Set]", result))
        leveled = cast("list[list[MLWE_Set]]", result)
        result_leveled = []
        for lvl in range(len(leveled[0])):
            result_lvl_i = [leveled[i][lvl] for i in range(len(gens))]
            result_leveled.append(MLWE_Set().flatten_array(result_lvl_i))
        return result_leveled

    def automorphism(
        self, c: CtT, gen: int, ksk: MLWE_Set | list[MLWE_Set], n_threads: int = 0
    ) -> CtT:
        ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[c.lvl]
        out = c.new_like(lvl=c.lvl, ring=self.rings[c.lvl])
        with local_num_threads(n_threads):
            c.to_coeff()
            lib_rlwe.lib.mlwe_automorphism_RNSc_GHS(out.obj, c.obj, gen, ksk.obj, c.lvl)
        out.repr = repr.coeff
        return out

    def automorphisms(
        self,
        c: CtT,
        gens: Sequence[int],
        ksks: Sequence[MLWE_Set | list[MLWE_Set]],
        n_threads: int = 0,
    ) -> list[CtT]:
        """Applies each automorphism ``gens[i]`` to ``c``, with key ``ksks[i]``.

        Same results as :meth:`automorphism` per generator, up to noise, but ``c``
        is decomposed once and the decomposition reused (hoisting), so each extra
        automorphism only costs its key products. All keys must share a gadget and
        a ring, as automorphism keys generated together for one level do.
        """
        if len(gens) != len(ksks):
            raise ValueError("expected one key per generator")
        if not gens:
            return []
        self._check_generators(gens)
        keys = [k if isinstance(k, MLWE_Set) else k[c.lvl] for k in ksks]
        c.to_coeff()
        outs = [c.new_like(lvl=c.lvl, ring=self.rings[c.lvl]) for _ in gens]
        hoisted = lib_rlwe.lib.mlwe_hoist(c.obj, keys[0].obj)
        try:
            status = lib_rlwe.lib.mlwe_automorphisms_RNSc_GHS_hoisted(
                ffi.new("void *[]", [out.obj for out in outs]),
                hoisted,
                ffi.new("uint64_t[]", list(gens)),
                ffi.new("void *[]", [k.obj for k in keys]),
                len(gens),
                n_threads,
            )
        finally:
            lib_rlwe.lib.free_mlwe_hoisted(hoisted)
        if status != 0:
            raise ValueError(
                "the keys do not share one gadget, ring and component layout"
            )
        for out in outs:
            out.repr = repr.coeff
        return outs

    def hoisted_automorphism_batch(
        self,
        cts: Sequence[CtT],
        gens: Sequence[Sequence[int]],
        ksks: Sequence[Sequence[MLWE_Set | list[MLWE_Set]]],
        n_threads: int = 0,
    ) -> list[list[CtT]]:
        """Apply several automorphisms to each of several ciphertexts.

        Returns one list per ciphertext: entry ``i`` of list ``j`` is
        ``automorphism(cts[j], gens[j][i], ksks[j][i])``, in the NTT domain. For
        example, with ``gens = [[5, 25], [5]]`` the first ciphertext gets two
        results and the second one.

        This is :meth:`automorphisms` for each ciphertext, in one native call:
        each is decomposed once for all its automorphisms.

        The ciphertexts must share a level. They may be in either domain, and are
        not modified. The keys for one ciphertext must share a gadget and a ring.
        """
        if not len(cts) == len(gens) == len(ksks) or any(
            len(g) != len(k) for g, k in zip(gens, ksks, strict=True)
        ):
            raise ValueError("expected one key per generator")
        if not cts:
            return []
        lvl = cts[0].lvl
        if any(c.lvl != lvl for c in cts):
            raise ValueError("the ciphertexts must share a level")
        flat_gens = [gen for row in gens for gen in row]
        self._check_generators(flat_gens)
        keys = [k if isinstance(k, MLWE_Set) else k[lvl] for row in ksks for k in row]
        outs = [
            [c.new_like(lvl=lvl, ring=self.rings[lvl]) for _ in row]
            for c, row in zip(cts, gens, strict=True)
        ]
        status = lib_rlwe.lib.mlwe_automorphisms_RNSc_GHS_hoisted_batch(
            ffi.new("void *[]", [out.obj for row in outs for out in row]),
            ffi.new("void *[]", [c.obj for c in cts]),
            [0, *itertools.accumulate(map(len, gens))],
            flat_gens,
            ffi.new("void *[]", [k.obj for k in keys]),
            len(cts),
            n_threads,
        )
        if status != 0:
            raise ValueError(
                "the keys do not share one gadget, ring and component layout"
            )
        for row in outs:
            for out in row:
                out.repr = repr.ntt
        return outs

    def automorphism_batch(
        self,
        cts: Sequence[CtT],
        gens: Sequence[int],
        ksks: Sequence[MLWE_Set | list[MLWE_Set] | None],
        n_threads: int = 0,
    ) -> list[CtT]:
        """``automorphism(cts[i], gens[i], ksks[i])`` for every ``i``.

        The ciphertexts must share a level; they may be in either domain and are
        not modified. The results are in the coefficient domain. A generator of 1
        copies the ciphertext, and its key may be ``None``.
        """
        if not len(cts) == len(gens) == len(ksks):
            raise ValueError("expected one generator and one key per ciphertext")
        if not cts:
            return []
        lvl = cts[0].lvl
        if any(c.lvl != lvl for c in cts):
            raise ValueError("the ciphertexts must share a level")
        self._check_generators(gens)
        keys = []
        for gen, k in zip(gens, ksks, strict=True):
            if k is None and gen != 1:
                raise ValueError(f"no key for generator {gen}")
            keys.append(
                ffi.NULL
                if k is None
                else (k if isinstance(k, MLWE_Set) else k[lvl]).obj
            )
        outs = [c.new_like(lvl=lvl, ring=self.rings[lvl]) for c in cts]
        lib_rlwe.lib.mlwe_automorphism_RNSc_GHS_batch(
            ffi.new("void *[]", [out.obj for out in outs]),
            ffi.new("void *[]", [c.obj for c in cts]),
            ffi.new("uint64_t[]", list(gens)),
            ffi.new("void *[]", keys),
            len(cts),
            n_threads,
        )
        for out in outs:
            out.repr = repr.coeff
        return outs

    def automorphism_sum(
        self,
        cts: Sequence[CtT],
        gens: Sequence[int],
        ksks: Sequence[MLWE_Set | list[MLWE_Set] | None],
        n_threads: int = 0,
    ) -> CtT:
        """``sum_i automorphism(cts[i], gens[i], ksks[i])``.

        Cheaper than summing :meth:`automorphism_batch`: the key switches share
        one division by the special primes, so the sum also carries a single
        rounding error. The keys must share a ring and pass-through components,
        as automorphism keys for one level do. The ciphertexts must share a ring,
        level and rank; they may be in either domain and are not modified. The
        result is in the coefficient domain. A generator of 1 adds its
        ciphertext as is, and its key may be ``None``.
        """
        return self.automorphism_sum_batch([cts], [gens], [ksks], n_threads)[0]

    def automorphism_sum_batch(
        self,
        cts: Sequence[Sequence[CtT]],
        gens: Sequence[Sequence[int]],
        ksks: Sequence[Sequence[MLWE_Set | list[MLWE_Set] | None]],
        n_threads: int = 0,
    ) -> list[CtT]:
        """Compute several sums of automorphisms.

        Returns one ciphertext per sum: number ``j`` is
        ``automorphism_sum(cts[j], gens[j], ksks[j])``, the sum over ``i`` of
        ``automorphism(cts[j][i], gens[j][i], ksks[j][i])``. All are computed in
        one native call, each with a single division by the special primes.

        The three arguments have one list per sum, with at least one term. All
        the ciphertexts must share a ring, a level and a rank. The keys must be
        alike within a sum, as for :meth:`automorphism_sum`, not between sums.
        """
        if not len(cts) == len(gens) == len(ksks) or any(
            not len(c) == len(g) == len(k)
            for c, g, k in zip(cts, gens, ksks, strict=True)
        ):
            raise ValueError("expected one generator and one key per ciphertext")
        if any(not terms for terms in cts):
            raise ValueError("expected at least one term")
        if not cts:
            return []
        terms = [c for row in cts for c in row]
        ring, lvl = terms[0].ring, terms[0].lvl
        if any(c.ring != ring or c.lvl != lvl or c.r != terms[0].r for c in terms):
            raise ValueError("the ciphertexts must share one ring, level and rank")
        flat_gens = [gen for row in gens for gen in row]
        self._check_generators(flat_gens)
        keys = []
        for gen, k in zip(flat_gens, (k for row in ksks for k in row), strict=True):
            if k is None and gen != 1:
                raise ValueError(f"no key for generator {gen}")
            keys.append(
                ffi.NULL
                if k is None
                else (k if isinstance(k, MLWE_Set) else k[lvl]).obj
            )
        outs = [row[0].new_like() for row in cts]
        status = lib_rlwe.lib.mlwe_automorphism_sum_RNSc_GHS_batch(
            ffi.new("void *[]", [out.obj for out in outs]),
            ffi.new("void *[]", [c.obj for c in terms]),
            [0, *itertools.accumulate(map(len, cts))],
            flat_gens,
            ffi.new("void *[]", keys),
            len(cts),
            n_threads,
        )
        if status != 0:
            raise ValueError("the keys do not share one ring and component layout")
        for out in outs:
            out.repr = repr.coeff
        return outs

    def gen_automorphism_mux_keys(
        self,
        key: MLWE_Key,
        selections: Sequence[tuple[int, int]],
        lvl: int,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
    ) -> list[MLWE_Set]:
        """One :meth:`automorphism_mux` key per ``(gen, bit)`` in ``selections``,
        for ciphertexts at ``lvl`` under ``key``.

        Each key switches from ``(bit * Aut_gen(s), bit)`` to ``s``. Keys with
        bit 0 are drawn like the others, so the keys do not reveal the bits. All
        are drawn in one batch on ``n_threads`` (0: the library limit);
        ``gadget_params`` is as for :meth:`gen_ksk`.
        """
        key_ring = self.special_rings[lvl]
        key_at_ring = key.at_ring(key_ring)
        one = Polynomial(key_ring).from_bigint_array([1] + [0] * (self.N - 1))
        images: dict[int, list[RNSPolynomial]] = {}
        key_polys = []
        for gen, bit in selections:
            if bit not in (0, 1):
                raise ValueError("a multiplexer key selects with a bit")
            self._check_generators([gen])
            if gen not in images:
                images[gen] = [p.automorphism(gen) for p in key_at_ring.poly]
            key_polys.append([p * bit for p in images[gen]] + [one * bit])
        return self._gen_ksk_sets(key, key_polys, lvl, gadget_params, n_threads)

    def automorphism_mux(
        self,
        c: CtT,
        gens: Sequence[int],
        ksks: Sequence[MLWE_Set],
        n_threads: int = 0,
    ) -> CtT:
        """``sum_d b_d * automorphism(c, gens[d])``, ``b_d`` the bit encrypted in
        ``ksks[d]`` (:meth:`gen_automorphism_mux_keys`).

        With exactly one bit set, this applies the selected automorphism without
        revealing which: the B-to-1 mux-rotate of [CHKS25]. ``c`` is decomposed
        once for all terms, and the sum is divided by the special primes once.
        The keys must be for ``c``'s level and share a gadget. The result is in
        the coefficient domain; ``c`` is not modified.
        """
        return self.automorphism_mux_batch([c], gens, [ksks], n_threads)[0]

    def automorphism_mux_batch(
        self,
        cts: Sequence[CtT],
        gens: Sequence[int],
        ksks: Sequence[Sequence[MLWE_Set]],
        n_threads: int = 0,
        *,
        in_place: bool = False,
    ) -> list[CtT]:
        """:meth:`automorphism_mux` of each ``cts[i]`` with keys ``ksks[i]``, all
        over the same ``gens``, in one native call. With ``in_place``, the
        results overwrite ``cts``.
        """
        if len(cts) != len(ksks):
            raise ValueError("expected one list of keys per ciphertext")
        if not gens or any(len(k) != len(gens) for k in ksks):
            raise ValueError("expected one key per generator")
        self._check_generators(gens)
        if not cts:
            return []
        if in_place and len({id(c) for c in cts}) != len(cts):
            raise ValueError("the ciphertexts must be distinct")
        for c, keys in zip(cts, ksks, strict=True):
            for k in keys:
                key_ring = next(x for x in k.mlwe if x is not None)[0].ring
                if key_ring not in (self.special_rings[c.lvl], self.rings[c.lvl]):
                    raise ValueError("a key is not for the ciphertext's level")
        outs = list(cts) if in_place else [c.new_like() for c in cts]
        status = lib_rlwe.lib.mlwe_automorphism_mux_RNSc_GHS_batch(
            ffi.new("void *[]", [out.obj for out in outs]),
            ffi.new("void *[]", [c.obj for c in cts]),
            ffi.new("uint64_t[]", list(gens)),
            ffi.new("void *[]", [k.obj for keys in ksks for k in keys]),
            len(cts),
            len(gens),
            n_threads,
        )
        if status != 0:
            raise ValueError(
                "the keys do not share one ring and gadget, or are not "
                "multiplexer keys of the ciphertexts' rank"
            )
        for out in outs:
            out.repr = repr.coeff
        return outs

    def _check_generators(self, gens: Sequence[int]) -> None:
        for gen in gens:
            if not (0 < gen < 2 * self.N and gen % 2 == 1):
                raise ValueError(f"{gen} is not an odd generator below 2N")

    def linear_combination(
        self, cts: Sequence[CtT], coefficients: Sequence[RNSPolynomial]
    ) -> CtT:
        """``sum_i coefficients[i] * cts[i]``, with plaintext coefficients.

        Accumulated in one pass. All operands must be over one ring, and ``cts``
        must share type, level and rank. Operands not in the NTT domain are
        converted in place.
        """
        return self.linear_combinations(cts, [coefficients], n_threads=1)[0]

    def linear_combinations(
        self,
        cts: Sequence[CtT],
        rows: Sequence[Sequence[RNSPolynomial | None]]
        | PlaintextMatrix
        | IntegerMatrix,
        n_threads: int = 0,
    ) -> list[CtT]:
        """One :meth:`linear_combination` of ``cts`` per row of coefficients (a
        plaintext matrix times a vector of ciphertexts). ``None`` skips a term. A
        matrix applied to many vectors can be prepared once as a
        :class:`PlaintextMatrix`.

        With an :class:`IntegerMatrix`, the coefficients are integers. The
        results are in the domain the ciphertexts are in. When the ciphertexts
        are not all in one domain, they are moved to the NTT domain first.
        Each component is one integer-matrix product, as in
        :meth:`RNSRing.integer_linear_combinations`. On the generic path
        instead, each nonzero weight is one pass over its ciphertext; that is
        the path taken under `vfhe.arith.set_generic_only` and while the
        execution tape records.
        """
        if isinstance(rows, IntegerMatrix):
            return self._integer_linear_combinations(cts, rows, n_threads)
        matrix = rows if isinstance(rows, PlaintextMatrix) else PlaintextMatrix(rows)
        if not cts or matrix.n_columns != len(cts):
            raise ValueError("expected one coefficient per ciphertext in every row")
        ring = cts[0].ring
        if any(c.ring != ring or c.r != cts[0].r for c in cts) or (
            matrix.ring is not None and matrix.ring != ring
        ):
            raise ValueError("every operand must be over one ring and rank")
        self._to_ntt_batch(cts, n_threads)
        outs = [cts[0].new_like() for _ in range(matrix.n_rows)]
        lib_rlwe.lib.mlwe_RNS_linear_combinations(
            ffi.new("void *[]", [out.obj for out in outs]),
            ffi.new("void *[]", [c.obj for c in cts]),
            matrix.elements,
            matrix.n_rows,
            len(cts),
            n_threads,
        )
        for out in outs:
            out.repr = repr.ntt
        return outs

    def block_linear_combinations(
        self,
        cts: Sequence[CtT],
        blocks: Sequence[Sequence[PolynomialMatrix | SubringMatrix | None]],
        n_threads: int = 0,
    ) -> list[CtT]:
        """Multiply a plaintext matrix made of blocks by the ciphertexts ``cts``.

        Returns one ciphertext per row of the whole matrix, in the NTT domain, as
        :meth:`linear_combinations` does for a matrix in one piece. The blocks are
        prepared separately, so one that appears in several products, or twice in
        one, is prepared once.

        ``blocks[i][j]`` is the block in position ``(i, j)``, or ``None`` for zero.
        For example, with a 4 x 3 block ``A`` and a 4 x 2 block ``B``,
        ``[[A, B]]`` is a 4 x 5 matrix: it takes five ciphertexts and gives four.
        The blocks must fit together, as `vfhe.arith.ring_matrix.block_sizes`
        checks.

        ``cts`` has one ciphertext per column of the whole matrix, all over one
        ring and rank. They are moved to the NTT domain.

        Fastest when every block is a `SubringMatrix`, which multiplies by
        integers. Beside a `PolynomialMatrix`, such a block is first written out
        over the ciphertexts' ring (`SubringMatrix.embedded`).
        """
        heights, widths = block_sizes(blocks)
        if len(cts) != sum(widths):
            raise ValueError("expected one ciphertext per column of the matrix")
        ring = cts[0].ring
        if any(c.ring != ring or c.r != cts[0].r for c in cts):
            raise ValueError("every ciphertext must be over one ring and rank")
        present = [b for row in blocks for b in row if b is not None]
        in_subring = [b for b in present if isinstance(b, SubringMatrix)]
        if any(b.ring.N != in_subring[0].ring.N for b in in_subring):
            raise ValueError("every block in a subring must be over one ring")
        # The generic path, which the tape also takes, multiplies ring elements.
        generic = lib.arith_generic_only() or lib.arith_trace_is_enabled()
        if len(in_subring) == len(present) and not generic:
            self._to_ntt_batch(cts, n_threads)
            native = iter(SubringMatrix.prepare(in_subring, ring, n_threads))
            outs = [cts[0].new_like() for _ in range(sum(heights))]
            lib_rlwe.lib.mlwe_RNS_subring_matrix_linear_combinations(
                ffi.new("void *[]", [out.obj for out in outs]),
                ffi.new("void *[]", [c.obj for c in cts]),
                ffi.new(
                    "RNS_SubringMatrix[]",
                    [
                        ffi.NULL if b is None else next(native)
                        for row in blocks
                        for b in row
                    ],
                ),
                len(heights),
                len(widths),
                len(outs),
                len(cts),
                n_threads,
            )
            for out in outs:
                out.repr = repr.ntt
            return outs
        whole = PolynomialMatrix.from_blocks(
            [
                [b.embedded(ring) if isinstance(b, SubringMatrix) else b for b in row]
                for row in blocks
            ]
        )
        return MLWE_Scheme.linear_combinations(self, cts, whole, n_threads)

    def _integer_linear_combinations(
        self, cts: Sequence[CtT], matrix: IntegerMatrix, n_threads: int
    ) -> list[CtT]:
        if not cts or matrix.n_columns != len(cts):
            raise ValueError("expected one weight per ciphertext in every row")
        ring = cts[0].ring
        if any(c.ring != ring or c.r != cts[0].r for c in cts):
            raise ValueError("every ciphertext must be over one ring and rank")
        if any(c.repr != cts[0].repr for c in cts):
            self._to_ntt_batch(cts, n_threads)
        outs = [cts[0].new_like() for _ in range(matrix.n_rows)]
        out_objs = ffi.new("void *[]", [out.obj for out in outs])
        in_objs = ffi.new("void *[]", [c.obj for c in cts])
        if lib.arith_generic_only() or lib.arith_trace_is_enabled():
            # The generic path reads the integers only: no preparation.
            lib_rlwe.lib.mlwe_RNS_integer_linear_combinations(
                out_objs, in_objs, matrix.entries, matrix.n_rows, len(cts), n_threads
            )
        else:
            lib_rlwe.lib.mlwe_RNS_integer_matrix_linear_combinations(
                out_objs, in_objs, matrix.prepared(ring), n_threads
            )
        for out in outs:
            out.repr = cts[0].repr
        return outs

    def trace(self, c: CtT, ksk: MLWE_Set | list[MLWE_Set]) -> CtT:
        """The trace ``Tr_(K/Q)`` of ``c``'s message: the result decrypts to
        ``N`` times its constant coefficient. Evaluated over the tower of
        power-of-two cyclotomics, one automorphism per level [AP13], with the
        keys of :meth:`gen_ksk_trace`'s default generators (``N + 1, N/2 + 1,
        ..., 3``). :meth:`normalized_trace` gives the constant without the
        factor and with less noise.
        """
        ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[c.lvl]
        out = c.new_like(lvl=c.lvl, ring=self.rings[c.lvl])
        c.to_coeff()
        lib_rlwe.lib.mlwe_trace(out.obj, c.obj, ksk.obj, c.lvl)
        out.repr = repr.coeff
        return out

    def normalized_trace(
        self, c: CtT, ksk: MLWE_Set | list[MLWE_Set], n: int = 1
    ) -> CtT:
        """The normalized trace ``(n / N) Tr_(K/K_n)`` [AP13] of ``c``, ``K_n``
        the subring ``Z[X^(N/n)]``, each level halved before its automorphism
        after [LY26]: the result decrypts to the coefficients of ``c``'s
        message at the multiples of ``N / n`` and to zero elsewhere -- with
        ``n = 1``, to its constant coefficient, which :meth:`trace` gives
        multiplied by ``N``. Because of the halving, the noise is that of
        ``log2(N / n)`` key switches, which later levels do not amplify.
        ``ksk`` holds the automorphism keys for ``2^j + 1``, ``j = 1, ...,
        log2 N`` (:meth:`gen_ksk_trace` with those generators, as for
        :meth:`trace_pack`).
        """
        if n < 1 or self.N % n or n & (n - 1):
            raise ValueError("n must be a power of two dividing N")
        ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[c.lvl]
        out = c.new_like(lvl=c.lvl, ring=self.rings[c.lvl])
        c.to_coeff()
        lib_rlwe.lib.mlwe_normalized_trace(out.obj, c.obj, n, ksk.obj)
        out.repr = repr.coeff
        return out

    def trace_pack(
        self, vec: list[MLWE], ksk: MLWE_Set | list[MLWE_Set], n_threads: int = 0
    ) -> MLWE:
        """Packs the constant coefficients of the ``len(vec)`` samples (a
        power of two, at one level) into one: it decrypts to the constant
        coefficient of ``vec[k]``'s message at ``k * N / len(vec)``, and to
        junk elsewhere. The packing of [CDKS21] with each level's difference
        halved before its automorphism [LY26], so the values keep their scale
        and the noise grows with ``log2 len(vec)`` key switches rather than
        with ``len(vec)^2``.
        ``ksk`` holds the automorphism keys for ``2^j + 1``, ``j = 1, ...``
        (:meth:`gen_ksk_trace` with those generators). The samples of
        ``vec`` are overwritten; the result is ``vec[0]``. The
        ``len(vec) / 2^j`` packings of level ``j`` are independent and run in
        parallel.
        """
        log_size = len(vec).bit_length() - 1
        if not vec or 1 << log_size != len(vec):
            raise ValueError("the number of samples must be a power of two")
        ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[vec[0].lvl]
        for c in vec:
            c.to_coeff()
        lib_rlwe.lib.mlwe_trace_pack(
            ffi.new("void*[]", [c.obj for c in vec]), log_size, ksk.obj, n_threads
        )
        vec[0].repr = repr.coeff
        return vec[0]

    def extract_lwe(self, c: MLWE, idx: int) -> LWE:
        """The LWE sample of coefficient ``idx`` of ``c``, under the key
        `MLWE_Key.extract_lwe_key` gives."""
        from .lwe import LWE

        c.to_coeff()
        obj = lib_rlwe.lib.mlwe_extract_LWE(c.obj, idx)
        return LWE(ring=c.ring, obj=obj, n=c.r * c.ring.N)

    def gen_packing_ksk(
        self,
        key_out: MLWE_Key,
        lwe_key: LWE_Key,
        lvl: int = 0,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
    ) -> MLWE_Set:
        """The key `packing_keyswitch` takes: for every coefficient ``s_i`` of
        ``lwe_key``, encryptions of ``s_i`` times the gadget under
        ``key_out``, at level ``lvl`` (any dimension). ``gadget_params`` is as
        in `gen_ksk`.
        """
        if self != key_out.scheme:
            raise ValueError("Scheme mismatch")
        special_ring = self.special_rings[lvl]
        gadget = self.gadget_scalars(lvl, gadget_params)
        key_out_special = MLWE_Key(
            key_out.key, key_out.error_distribution, self, ring=special_ring
        )
        # s_i * g is 1 times the scalar s_i * g, so one message serves the key.
        one = Polynomial(special_ring).from_array([1])
        scalars = [[s_i * g_p for g_p in g] for s_i in lwe_key.get_s() for g in gadget]
        samples = self.sample_scaled([one], scalars, key_out_special, lvl, n_threads)
        width = len(gadget)
        return MLWE_Set(
            [samples[i : i + width] for i in range(0, len(samples), width)],
            gadget_params=gadget_params,
            balanced=self.balanced,
        )

    def packing_keyswitch(
        self, extracted: list[LWE], packing_key: MLWE_Set, lvl: int = 0
    ) -> MLWE:
        """One sample at level ``lvl`` whose coefficient ``k`` decrypts to what
        ``extracted[k]`` does, under the key ``packing_key`` was generated for
        (by `gen_packing_ksk`). The samples may come from a ring of another
        dimension, but must be over the primes of that level.
        """
        first = next(x for x in packing_key.mlwe if x is not None)[0]
        if first.scheme != self:
            raise ValueError("the packing key is not a key of this scheme")
        ring = self.rings[lvl]
        if len(extracted) > ring.N:
            raise ValueError("more samples than the ring has coefficients")
        if sorted(extracted[0].ring.primes) != sorted(ring.primes):
            raise ValueError("the samples are not over the primes of that level")
        res = MLWE(self, lvl=lvl)
        lib_rlwe.lib.mlwe_full_packing_keyswitch(
            res.obj,
            ffi.new("void*[]", [c.obj for c in extracted]),
            len(extracted),
            packing_key.obj,
        )
        res.repr = repr.ntt
        return res

    def level_with_primes(self, ring: RNSRing) -> int:
        """The level of this scheme over the primes of ``ring``, compared by
        value, so ``ring`` may be of another dimension."""
        primes = sorted(ring.primes)
        for lvl, level_ring in enumerate(self.rings):
            if sorted(level_ring.primes) == primes:
                return lvl
        raise ValueError("no level of this scheme has the ring's primes")

    def gen_ring_switch_key(
        self,
        key_out: MLWE_Key,
        key_in: MLWE_Key,
        lvl: int,
        gadget_params: GadgetParams | None = None,
        n_threads: int = 0,
        hybrid: bool = True,
    ) -> MLWE_Set:
        """The key `ring_switch` [GHPS12] takes from ``key_in``, of a scheme
        over ``R_N``, to ``key_out``, of this one over ``R_n``, at level ``lvl``.
        One dimension divides the other, ``k`` the ratio; the ranks are free.

        Down (``N = k n``): for each component ``s_i`` of ``key_in``, keys for
        ``s_i^(0)`` and ``Y s_i^(k - j)``, ``j = 1, ..., k - 1``, where
        ``s_i^(l)`` holds coefficients ``l + k m`` of ``s_i``. Up (``n = k
        N``): a key for ``s_i(X^k)``. ``gadget_params``, ``n_threads`` and
        ``hybrid`` are as in `gen_ksk`.
        """
        N, n = key_in.scheme.N, self.N
        polys: list[list[int]] = []
        if N % n == 0:
            k = N // n
            for s_i in key_in.key:
                parts = [s_i[j::k] for j in range(k)]
                polys.append(parts[0])
                for j in range(1, k):
                    # Y * s_i^(k - j) in R_n: a negacyclic shift by one.
                    part = parts[k - j]
                    polys.append([-part[-1], *part[:-1]])
        elif n % N == 0:
            k = n // N
            for s_i in key_in.key:
                embedded = [0] * n
                embedded[::k] = s_i
                polys.append(embedded)
        else:
            raise ValueError("one ring dimension must divide the other")
        ring = self.rings[lvl]
        return self.gen_ksk_for_level(
            key_out,
            [Polynomial(ring).from_array(p) for p in polys],
            lvl,
            gadget_params,
            n_threads=n_threads,
            hybrid=hybrid,
        )

    def ring_switch(
        self, c: MLWE | Sequence[MLWE], ksk: MLWE_Set, n_threads: int = 0
    ) -> MLWE:
        """Ring switching [GHPS12]: ``c``, a sample of a scheme over ``R_N``,
        as a sample of this one over ``R_n`` under the key ``ksk`` switches to
        (`gen_ring_switch_key`), at the level with ``c``'s primes. ``R_n`` is
        ``Z[X^k]`` inside ``R_N`` or contains ``R_N`` as ``Z[Y^k]``, whichever
        the dimensions say.

        Down (``N = k n``), ``c`` is read as a sample of rank ``k r`` over
        ``R_n`` and key-switched (where [GHPS12] key-switches into the subring
        and traces the ciphertext); the result decrypts to coefficients
        ``k m`` of what ``c`` decrypts to, at ``m``: exactly the message when
        it lies in ``Z[X^k]``, its other coefficients dropped otherwise. Up
        (``n = k N``), it decrypts to ``m(Y^k)``; given a list of up to ``k``
        samples (one ring, one rank), to ``sum_i Y^i m_i(Y^k)``, coefficient
        ``i + k m`` holding coefficient ``m`` of ``m_i`` -- with ``k`` of
        them, the inverse of the split going down. The only noise added is
        one key switch's.
        """
        samples = [c] if isinstance(c, MLWE) else list(c)
        first_in = samples[0]
        lvl = self.level_with_primes(first_in.ring)
        N, n = first_in.ring.N, self.N
        if N % n and n % N:
            raise ValueError("one ring dimension must divide the other")
        if len(samples) > max(n // N, 1):
            raise ValueError(
                "at most n / N samples, and only switching up to a larger ring"
            )
        if any(x.ring != first_in.ring or x.r != first_in.r for x in samples):
            raise ValueError("the samples must share a ring and a rank")
        rank = first_in.r * (N // n) if n <= N else first_in.r
        first = next(x for x in ksk.mlwe if x is not None)[0]
        if (
            first.scheme != self
            or len(ksk.mlwe) != rank
            or first.ring.mask
            not in (self.special_rings[lvl].mask, self.rings[lvl].mask)
        ):
            raise ValueError(
                "the key is not a ring-switch key of this scheme from the "
                "sample's dimension and rank, at its level"
            )
        out = MLWE(self, lvl=lvl)
        with local_num_threads(n_threads):
            for x in samples:
                x.to_coeff()
            lib_rlwe.lib.mlwe_ring_switch(
                out.obj,
                ffi.new("void *[]", [x.obj for x in samples]),
                len(samples),
                ksk.obj,
            )
        out.repr = repr.coeff
        return out

    def sample(
        self,
        msg: RNSPolynomial,
        key: MLWE_Key,
        out: MLWE | None = None,
        lvl: int | None = None,
        seeded: bool | None = None,
    ) -> MLWE:
        """Samples an MLWE ciphertext of the given message polynomial under the given key.

        Args:
            msg: The message polynomial, over a ring that has every prime of
                the sample's.
            key: The MLWE key.
            out: Optional MLWE object to store the result.
            seeded: Expand the mask from a fresh 32-byte seed, kept as
                `MLWE.seed` (default: `seeded_encryption`).

        Returns:
            The sampled MLWE ciphertext.
        """
        if not out:
            out = self.ciphertext_type(self, lvl=lvl)
        if msg.ring.base != out.ring.base or not out.ring.is_quotient_ring(msg.ring):
            raise ValueError(
                "the message's ring must have every prime of the sample's: load "
                "or encode the message over the sample's ring"
            )
        # Products run over the primes both operands hold, so the key must
        # hold every prime of the sample's ring.
        if key.ring.mask & out.ring.mask != out.ring.mask:
            key = key.at_ring(out.ring)
        msg.to_coeff()
        if self.seeded_encryption if seeded is None else seeded:
            seed = entropy.bytes(SEED_BYTES)
            lib_rlwe.lib.mlwe_RNSc_sample_seeded(
                out.obj, key.obj, msg.as_element(), seed, len(seed)
            )
            out.seed = seed
        else:
            lib_rlwe.lib.mlwe_RNSc_sample(out.obj, key.obj, msg.as_element())
            out.seed = None
        out.repr = repr.coeff
        return out

    def sample_batch(
        self,
        msgs: Sequence[RNSPolynomial],
        key: MLWE_Key,
        lvl: int = 0,
        n_threads: int = 0,
    ) -> list[MLWE]:
        """:meth:`sample` of each of ``msgs``, at level ``lvl``, in one native
        call.

        The messages must be over the level's ring. Each sample is drawn as
        :meth:`sample_scaled` draws one: from a fresh mask seed, kept as
        `MLWE.seed`, and a fresh secret noise seed, all drawn in order on the
        calling thread, so the samples do not depend on the thread count. They
        come back in the NTT domain, as :attr:`ciphertext_type`.
        """
        ring = self.rings[lvl]
        ones = [[1] * ring.ell]
        return self._sample_scaled(
            msgs, ones, key.at_ring(ring), lvl, n_threads, self.ciphertext_type
        )

    def sample_scaled(
        self,
        msgs: Sequence[RNSPolynomial],
        scalars: Sequence[Sequence[int]],
        key: MLWE_Key,
        lvl: int | None = None,
        n_threads: int = 0,
    ) -> list[MLWE]:
        """Fresh samples of every message times every scalar, message-major.

        Entry ``i * len(scalars) + k`` encrypts ``msgs[i] * scalars[k]`` under
        ``key`` and in its ring, where the messages must live. A scalar is one
        integer per prime of that ring, in ``ring.primes`` order, as
        :meth:`gadget_scalars` gives them. Key generation samples through here.

        Each sample is a function of a mask seed, kept as `MLWE.seed` as
        :meth:`sample` keeps it, and a secret noise seed, all drawn in order on the
        calling thread, so the samples do not depend on the thread count: under
        ``entropy.deterministic`` any count gives the same keys. They come back in
        NTT form, where keys are used.
        """
        return self._sample_scaled(msgs, scalars, key, lvl, n_threads, MLWE)

    def _sample_scaled(
        self,
        msgs: Sequence[RNSPolynomial],
        scalars: Sequence[Sequence[int]],
        key: MLWE_Key,
        lvl: int | None,
        n_threads: int,
        sample_type: type[MLWE],
    ) -> list[MLWE]:
        """:meth:`sample_scaled`, with the samples as ``sample_type``."""
        ring = key.ring
        if ffi.cast("RNS_MLWE_Key", key.obj).r != self.r:
            raise ValueError("the key is not of the scheme's rank")
        for m in msgs:
            if m.ring.mask != ring.mask or m.ring.base != ring.base:
                raise ValueError("every message must live in the key's ring")
        # The caller's polynomials stay as they are: one may be shared with
        # another thread.
        msgs = [m if m.repr == repr.ntt else m.copy() for m in msgs]
        for m in msgs:
            m.to_NTT()
        elements = ffi.new("ArithElement[]", len(msgs))
        for slot, m in zip(elements, msgs, strict=True):
            slot.handle = m.obj
            slot.domain = domain_of(m.repr)
        rows = []
        for scalar in scalars:
            if len(scalar) != ring.ell:
                raise ValueError(
                    f"expected {ring.ell} values per scalar, got {len(scalar)}"
                )
            rows.append(
                ring.scalar_array(
                    [v % p for v, p in zip(scalar, ring.primes, strict=True)]
                )
            )
        count = len(msgs) * len(rows)
        handles = ffi.new("void*[]", count)
        seeds = ffi.new("uint8_t[]", SEED_BYTES * count)
        lib_rlwe.lib.mlwe_RNS_sample_scaled_batch(
            handles,
            ring.arith_ring,
            key.obj,
            elements,
            len(msgs),
            ffi.new("uint64_t*[]", rows),
            len(rows),
            seeds,
            n_threads,
        )
        if lvl is None:
            lvl = self.level_of_ring(ring, strict=False)
        seed_bytes = ffi.buffer(seeds)[:]
        out = []
        for i, handle in enumerate(handles):
            c = sample_type(self, lvl=lvl, ring=ring, obj=handle)
            c.repr = repr.ntt
            c.seed = seed_bytes[i * SEED_BYTES : (i + 1) * SEED_BYTES]
            out.append(c)
        return out

    def gen_public_key(
        self, key: MLWE_Key, lvl: int = 0, n_threads: int = 0
    ) -> MLWE_PublicKey:
        """Generate the public key of the secret key ``key`` at level ``lvl``.

        Returns an `MLWE_PublicKey` whose rows are ``scheme.r`` fresh samples
        of zero under ``key``: row ``i`` is ``(a_i, b_i)`` with
        ``b_i = <a_i, s> + e_i``, where ``s`` is the secret key and ``e_i``
        is noise from the key's error distribution. Together the rows are the
        matrix ``A`` and the vector ``b = A s + e`` of a module-LWE public
        key [LPR10, LS15].

        Anyone holding the public key can encrypt with
        :meth:`sample_under_public_key`; only ``key`` decrypts.

        The rows are drawn as :meth:`sample_batch` draws its samples.

        [LPR10] Lyubashevsky, Peikert, Regev. On Ideal Lattices and Learning
        with Errors over Rings. EUROCRYPT 2010.
        [LS15] Langlois, Stehlé. Worst-case to average-case reductions for
        module lattices. Designs, Codes and Cryptography, 2015.
        """
        ring = self.rings[lvl]
        zero = Polynomial(ring).from_array([0])
        rows = self._sample_scaled(
            [zero] * self.r, [[1] * ring.ell], key.at_ring(ring), lvl, n_threads, MLWE
        )
        return MLWE_PublicKey(rows, key.error_distribution, lvl)

    def sample_under_public_key(
        self,
        msg: RNSPolynomial,
        public_key: MLWE_PublicKey,
        *,
        weight_distribution: Distribution | None = None,
        error_distribution: Distribution | None = None,
    ) -> MLWE:
        """Encrypt ``msg`` with a public key, without the secret key.

        Returns a fresh sample of ``msg``, in the NTT domain, of the
        scheme's :attr:`ciphertext_type`. :meth:`linear_decrypt` under the
        secret key reads it as it reads a sample made by :meth:`sample`.

        The sample is ``sum_i u_i * row_i + (e_1, e_2 + msg)``
        ([LPR10]'s encryption, at rank ``scheme.r``):

        - ``row_i`` are the public key's rows;
        - ``u_i`` are fresh polynomials, one per row, with independent
          coefficients from ``weight_distribution``;
        - ``e_1`` (one polynomial per mask component) and ``e_2`` are fresh
          noise from ``error_distribution``.

        For example, with weights from one centered binomial and noise from
        another::

            scheme.sample_under_public_key(
                msg,
                public_key,
                weight_distribution=CenteredBinomial(3),
                error_distribution=CenteredBinomial(2),
            )

        Both must be wide enough for module-LWE to be hard with ``u`` as the
        secret: that is what hides ``msg`` from whoever holds the public key.

        With ``s`` the secret key and ``e`` the noise of the public key's
        rows, :meth:`linear_decrypt` gives
        ``msg + <u, e> - <e_1, s> + e_2``. When all of them have mean 0,
        each coefficient of that noise has variance
        ``N r (Var(u) Var(e) + Var(e_1) Var(s)) + Var(e_2)``.

        ``msg`` must be over the ring of the public key's level. The
        sample's `MLWE.seed` is None: its mask is not the expansion of a
        seed.

        :param weight_distribution: the distribution of the coefficients of
            the ``u_i``. The default is ``UniformTernary()``, uniform in
            ``{-1, 0, 1}``.
        :param error_distribution: the distribution of the coefficients of
            ``e_1`` and ``e_2``. The default is the public key's.

        Raises ``TypeError`` when either is not a `vfhe.stats.Distribution`.
        """
        if weight_distribution is None:
            weight_distribution = UniformTernary()
        if error_distribution is None:
            error_distribution = public_key.error_distribution
        for distribution in (weight_distribution, error_distribution):
            if not isinstance(distribution, Distribution):
                raise TypeError(
                    f"expected a vfhe.stats distribution, got {distribution!r}"
                )
        rows = public_key.rows
        ring = rows[0].ring
        if msg.ring.mask != ring.mask or msg.ring.base != ring.base:
            raise ValueError("the message must be over the public key's ring")
        if len(rows) != self.r:
            raise ValueError("the public key is not of the scheme's rank")
        weights = [ring.random_element_from(weight_distribution) for _ in range(self.r)]
        body = ring.random_element_from(error_distribution)
        body += msg
        noise = self.ciphertext_type.from_components(
            self,
            [ring.random_element_from(error_distribution) for _ in range(self.r)],
            body,
            lvl=public_key.lvl,
        )
        # The noise sample is the left operand, so the sum has its class.
        out = noise + self.linear_combination(rows, weights)
        out.seed = None
        return out

    def linear_decrypt(
        self,
        rlwe: MLWE,
        key: MLWE_Key,
        out: RNSPolynomial | None = None,
        ring: RNSRing | None = None,
    ):
        """The linear part of decrypting ``rlwe`` under ``key``, in the NTT domain.

        This is ``b - sum_i a_i * s_i``: the encoded message plus the noise,
        before any rounding or decoding.

        With ``ring`` (a quotient of the ciphertext's ring), it is computed modulo
        that smaller modulus only.

        An extended product (rank :attr:`extended_rank`, see :meth:`multiply`)
        is decrypted under the extended key of :meth:`tensor_product`'s slot
        order, ``-(s_i * s_j)`` for the quadratic components and ``s_i`` for the
        linear ones, which gives the product of its factors' linear
        decryptions.
        """
        target = rlwe.ring if ring is None else ring
        if not target.is_quotient_ring(rlwe.ring):
            raise ValueError("ring must be a quotient of the ciphertext's ring")
        if not out:
            out = Polynomial(target)
        # Products run over the primes both operands hold, so the key's primes
        # select the target's; otherwise use the key over the target (cached).
        if key.ring.mask & rlwe.ring.mask == target.mask:
            key_at_ring = key
        else:
            key_at_ring = key.at_ring(target)
        if rlwe.r == self.extended_rank:
            native_key = key_at_ring.extended_key_obj()
        elif rlwe.r == ffi.cast("RNS_MLWE_Key", key_at_ring.obj).r:
            native_key = key_at_ring.obj
        else:
            raise ValueError("the sample's rank is not the key's")
        rlwe.to_NTT()
        lib_rlwe.lib.mlwe_RNS_linear_decrypt(out.as_element(), rlwe.obj, native_key)
        out.repr = repr.ntt
        return out

    def tensor_product(self, in1: MLWE, in2: MLWE) -> list[RNSPolynomial]:
        """Symmetric tensor product of the r+1 components of ``in1`` and ``in2``.

        Since ``linear_decrypt(c) = b - sum_i a_i * s_i``, the product of the two
        linear decryptions is quadratic in the key::

            b1*b2 - sum_i (a1_i*b2 + b1*a2_i) * s_i + sum_{i<=j} q_ij * s_i*s_j

        with ``q_ij = a1_i*a2_j + a1_j*a2_i`` (``i < j``) and
        ``q_ii = a1_i*a2_i``. The returned polynomials follow the extended key's
        slot order: the ``r*(r+1)/2`` quadratic components ``q_ij`` (pairs
        ``i <= j``, lexicographic), then the r linear components, then the
        constant term ``b1*b2`` last. Their keys are ``-(s_i * s_j)`` for the
        quadratic slots (see :meth:`quadratic_key_polys`) and ``s_i`` for the
        linear ones, which is why relinearization key-switches the former and
        passes the latter through.

        At rank 1 the layout coincides with the convolution of the coefficient
        vectors ``(a, b)``; at higher ranks it does not (distinct key terms would
        collide in a single index-sum slot).

        Args:
            in1: The first MLWE ciphertext.
            in2: The second MLWE ciphertext.

        Returns:
            A list of ``extended_rank + 1`` RNSPolynomial objects.
        """
        if in1.ring != in2.ring:
            raise ValueError("Ciphertexts must be in the same ring")
        if in1.scheme.r != in2.scheme.r:
            raise ValueError("Ciphertexts must have the same rank")
        in1.to_NTT()
        in2.to_NTT()
        out_polys = [Polynomial(in1.ring) for _ in range(self.extended_rank + 1)]
        for p in out_polys:
            p.repr = repr.ntt
        # The kernel writes whole elements, so it needs an array of them, not
        # of bare handles; the storage behind each is the polynomial's own.
        out_elements = ffi.new("ArithElement[]", self.extended_rank + 1)
        for slot, poly in zip(out_elements, out_polys, strict=True):
            slot.handle = poly.obj
            slot.domain = domain_of(poly.repr)
        lib_rlwe.lib.mlwe_tensor_product(out_elements, in1.obj, in2.obj)
        return out_polys

    def multiply(
        self,
        in1: CtT,
        in2: MLWE,
        ksk: MLWE_Set | list[MLWE_Set] | None = None,
        n_threads: int = 0,
    ) -> CtT:
        """Tensors the two ciphertexts and (optionally) relinearizes.

        Args:
            in1: The first MLWE ciphertext.
            in2: The second MLWE ciphertext.
            ksk: The relinearization key set. If ``None``, relinearization is
                skipped and the extended product (rank
                :attr:`extended_rank`) is returned; feed it to
                :meth:`relinearize` to reduce it back to rank r.

        Returns:
            A rank-r product when ``ksk`` is given, otherwise the extended
            product of rank :attr:`extended_rank` (with ``is_extended`` set).
        """
        if in1.ring != in2.ring:
            raise ValueError("Ciphertexts must be in the same ring")
        if in1.scheme != in2.scheme:
            raise ValueError("Ciphertexts must be from the same scheme")
        if in1.lvl != in2.lvl:
            raise ValueError("Ciphertexts must have the same level")
        with local_num_threads(n_threads):
            in1.to_NTT()
            in2.to_NTT()

            if ksk is None:
                out = in1.new_like(lvl=in1.lvl, rank=in1.scheme.extended_rank)
                out.is_extended = True
                lib_rlwe.lib.mlwe_multiply(out.obj, in1.obj, in2.obj, ffi.NULL)
                out.repr = repr.ntt
                return out

            ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[in1.lvl]
            # Relinearization key-switches into the extended ring, so the output
            out = in1.new_like(lvl=in1.lvl, ring=in1.scheme.rings[in1.lvl])
            lib_rlwe.lib.mlwe_multiply(out.obj, in1.obj, in2.obj, ksk.obj)
        out.repr = repr.ntt
        return out

    def multiply_batch(
        self,
        lhs: Sequence[CtT],
        rhs: Sequence[MLWE],
        ksk: MLWE_Set | list[MLWE_Set] | None = None,
        n_threads: int = 0,
        *,
        lvl: int | None = None,
    ) -> list[CtT]:
        """``multiply(lhs[i], rhs[i], ksk)`` for every ``i``. All ciphertexts must
        share one ring and level.

        With ``lvl`` (and ``ksk``), each product is also round-divided to that
        level (:meth:`MLWE.round_division`), whose ring must be a quotient of the
        operands'; the results are then in the coefficient domain.
        """
        if len(lhs) != len(rhs):
            raise ValueError("expected as many right operands as left ones")
        if not lhs:
            return []
        ring, in_lvl = lhs[0].ring, lhs[0].lvl
        if any(c.ring != ring or c.lvl != in_lvl for c in (*lhs, *rhs)):
            raise ValueError("the ciphertexts must share one ring and level")
        if lvl is not None and (
            ksk is None or not self.rings[lvl].is_quotient_ring(ring)
        ):
            raise ValueError(
                "dividing the products needs a key and a level whose ring is a "
                "quotient of the operands'"
            )
        operands = [*lhs, *rhs]
        # Workers convert their operands to the NTT domain in place, which is
        # only safe for an operand used once; the others are converted here.
        uses = collections.Counter(id(c) for c in operands)
        self._to_ntt_batch([c for c in operands if uses[id(c)] > 1], n_threads)
        if ksk is None:
            key = ffi.NULL
            outs = [a.new_like(lvl=in_lvl, rank=self.extended_rank) for a in lhs]
            for out in outs:
                out.is_extended = True
        else:
            key = (ksk if isinstance(ksk, MLWE_Set) else ksk[in_lvl]).obj
            outs = [a.new_like(lvl=in_lvl, ring=self.rings[in_lvl]) for a in lhs]
        args = (
            ffi.new("void *[]", [out.obj for out in outs]),
            ffi.new("void *[]", [a.obj for a in lhs]),
            ffi.new("void *[]", [b.obj for b in rhs]),
            key,
        )
        if lvl is None:
            lib_rlwe.lib.mlwe_multiply_batch(*args, len(lhs), n_threads)
        else:
            lib_rlwe.lib.mlwe_multiply_round_division_batch(
                *args, self.rings[lvl].arith_ring, len(lhs), n_threads
            )
        for c in operands:
            c.repr = repr.ntt
        for out in outs:
            if lvl is None:
                out.repr = repr.ntt
            else:
                out.repr = repr.coeff
                out.lvl = lvl
                out.ring = self.rings[lvl]
        return outs

    def multiply_plain_batch(
        self,
        cts: Sequence[CtT],
        plaintexts: Sequence[RNSPolynomial],
        n_threads: int = 0,
        *,
        lvl: int | None = None,
    ) -> list[CtT]:
        """``cts[i] * plaintexts[i]`` for every ``i``, in one native call.

        The ciphertexts must share one ring and level, and each plaintext's
        ring must be that ring or a quotient of it. A ciphertext or a plaintext
        may appear several times. The ciphertexts, and the plaintexts over their
        ring, are left in the NTT domain.

        With ``lvl``, each product is also round-divided to that level
        (:meth:`MLWE.round_division`), whose ring must be a quotient of the
        ciphertexts'; the results are then in the coefficient domain.
        """
        if len(cts) != len(plaintexts):
            raise ValueError("expected as many plaintexts as ciphertexts")
        if not cts:
            return []
        ring, in_lvl = cts[0].ring, cts[0].lvl
        if any(c.ring != ring or c.lvl != in_lvl for c in cts):
            raise ValueError("the ciphertexts must share one ring and level")
        if any(
            p.ring != ring and not p.ring.is_quotient_ring(ring) for p in plaintexts
        ):
            raise ValueError(
                "a plaintext's ring must be a quotient of the ciphertexts'"
            )
        if lvl is not None and not self.rings[lvl].is_quotient_ring(ring):
            raise ValueError("the level's ring must be a quotient of the ciphertexts'")
        polys = [p if p.ring == ring else p.base_extend(ring) for p in plaintexts]
        # The native call converts its operands to the NTT domain in place,
        # which is only safe for one used once in it; the others are converted
        # here.
        uses = collections.Counter(map(id, cts))
        self._to_ntt_batch([c for c in cts if uses[id(c)] > 1], n_threads)
        uses = collections.Counter(map(id, polys))
        for p in polys:
            if uses[id(p)] > 1:
                p.to_NTT()
        elements = ffi.new("ArithElement[]", len(polys))
        for element, p in zip(elements, polys, strict=True):
            element.handle = p.obj
            element.domain = domain_of(p.repr)
        outs = [c.new_like() for c in cts]
        lib_rlwe.lib.mlwe_RNS_mul_by_poly_batch(
            ffi.new("void *[]", [out.obj for out in outs]),
            ffi.new("void *[]", [c.obj for c in cts]),
            elements,
            ffi.NULL if lvl is None else self.rings[lvl].arith_ring,
            len(cts),
            n_threads,
        )
        for x in (*cts, *polys):
            x.repr = repr.ntt
        for out in outs:
            if lvl is None:
                out.repr = repr.ntt
            else:
                out.repr = repr.coeff
                out.lvl = lvl
                out.ring = self.rings[lvl]
        return outs

    def round_division_batch(
        self, cts: Sequence[CtT], lvl: int, n_threads: int = 0
    ) -> list[CtT]:
        """:meth:`MLWE.round_division` of each (distinct) ciphertext to level ``lvl``,
        in place.
        """
        if len({id(c) for c in cts}) != len(cts):
            raise ValueError("the ciphertexts must be distinct")
        ring = self.rings[lvl]
        if any(not ring.is_quotient_ring(c.ring) for c in cts):
            raise ValueError(
                "the level's ring must be a quotient of every ciphertext's"
            )
        lib_rlwe.lib.mlwe_round_division_batch(
            ffi.new("void *[]", [c.obj for c in cts]),
            ring.arith_ring,
            len(cts),
            n_threads,
        )
        for c in cts:
            c.repr = repr.coeff
            c.lvl = lvl
            c.ring = ring
        return list(cts)

    def _to_ntt_batch(self, cts: Sequence[MLWE], n_threads: int) -> None:
        """Moves the distinct ``cts`` not yet in the NTT domain there, in one native
        call.
        """
        pending = list({id(c): c for c in cts if c.repr != repr.ntt}.values())
        if pending:
            lib_rlwe.lib.mlwe_RNSc_to_RNS_batch(
                ffi.new("void *[]", [c.obj for c in pending]), len(pending), n_threads
            )
            for c in pending:
                c.repr = repr.ntt

    def relinearize(
        self, c_ext: CtT, ksk: MLWE_Set | list[MLWE_Set], n_threads: int = 0
    ) -> CtT:
        """Relinearize an extended product back to rank r.

        Reuses the GHS hybrid key-switch: the rlk key-switches the quadratic
        components and copies the linear ones through (their NULL slots).
        """
        ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[c_ext.lvl]
        out = c_ext.new_like(lvl=c_ext.lvl, ring=self.rings[c_ext.lvl])
        with local_num_threads(n_threads):
            c_ext.to_coeff()
            lib_rlwe.lib.mlwe_RNSc_GHS_hybrid_keyswitch(
                out.obj, c_ext.obj, ksk.obj, c_ext.lvl
            )
        out.repr = repr.coeff
        return out

    def relinearize_batch(
        self,
        cts: Sequence[CtT],
        ksk: MLWE_Set | list[MLWE_Set],
        n_threads: int = 0,
    ) -> list[CtT]:
        """:meth:`relinearize` of each (distinct) extended product, all at one
        level, in one native call. The products are left in the coefficient
        domain, as :meth:`relinearize` leaves its input.
        """
        if not cts:
            return []
        lvl, ring = cts[0].lvl, cts[0].ring
        if any(c.lvl != lvl or c.ring != ring for c in cts):
            raise ValueError("the products must share one ring and level")
        if len({id(c) for c in cts}) != len(cts):
            raise ValueError("the products must be distinct")
        ksk = ksk if isinstance(ksk, MLWE_Set) else ksk[lvl]
        if any(c.r != len(ksk.mlwe) for c in cts):
            raise ValueError("the key needs one component per product component")
        return self._keyswitch_batch(cts, ksk, n_threads)


#: The matrix of plaintext coefficients `MLWE_Scheme.linear_combinations` takes:
#: another name for `vfhe.arith.PolynomialMatrix`.
PlaintextMatrix = PolynomialMatrix


class MLWE_Key:
    """A secret key of an `MLWE_Scheme`.

    - ``key``: the ``scheme.r`` polynomials of the key, each as the list of
      its integer coefficients.
    - ``error_distribution``: the distribution of the noise in the
      encryptions made with the key, a `vfhe.stats.Distribution`.
    - ``scheme``: the scheme the key belongs to.
    - ``ring``: the ring the key is represented over, by default
      ``scheme.rings[0]``.
    """

    def __init__(
        self,
        key: list[list[int]],
        error_distribution: Distribution,
        scheme: MLWE_Scheme,
        ring: RNSRing | None = None,
    ):
        if len(key) != scheme.r:
            raise ValueError("failed: len(key) != scheme.r")
        self.key = key
        self.scheme = scheme
        self.error_distribution = error_distribution
        if not isinstance(error_distribution, Distribution):
            raise TypeError(
                "a key's error distribution is a vfhe.stats distribution, for "
                f"instance DiscreteGaussian(3.2); got {error_distribution!r}"
            )
        error = error_distribution.as_native()
        if ring is None:
            ring = scheme.rings[0]
        self.ring = ring
        # the key is copied verbatim into signed int64 coeffs; wrap negatives into
        # two's-complement uint64.
        concat_key = [
            x & 0xFFFFFFFFFFFFFFFF for x in functools.reduce(operator.iadd, key, [])
        ]
        self.obj = lib_rlwe.lib.mlwe_new_RNS_key_from_array(
            ffi.new("uint64_t[]", concat_key),
            ring.N,
            scheme.r,
            ring.ell,
            ring.base,
            error,
        )
        self.poly = [Polynomial(ring).from_array(s_i) for s_i in key]
        for p in self.poly:
            p.to_NTT()
        struct = ffi.cast("RNS_MLWE_Key", self.obj)
        for i in range(scheme.r):
            ring.lib.arith_copy(
                struct.ring, ffi.addressof(struct.s[i]), self.poly[i].as_element()
            )

    def __del__(self) -> None:
        if hasattr(self, "obj") and self.obj:
            lib_rlwe.lib.free_mlwe_RNS_key(self.obj)
        extended = self.__dict__.get("_extended_key_obj")
        if extended is not None:
            lib_rlwe.lib.free_mlwe_RNS_key(extended)

    def at_ring(self, ring: RNSRing) -> MLWE_Key:
        """This key over ``ring``, built on first use and cached on the key."""
        if ring.mask == self.ring.mask:
            return self
        cache = self.__dict__.setdefault("_at_ring", {})
        if ring.mask not in cache:
            cache[ring.mask] = MLWE_Key(
                self.key, self.error_distribution, self.scheme, ring=ring
            )
        return cache[ring.mask]

    def extended_key_obj(self) -> Any:
        """The native key an extended product decrypts under, over this key's
        ring: :meth:`MLWE_Scheme.quadratic_key_polys`, then the ``s_i``. Built
        on first use and cached on the key."""
        native = self.__dict__.get("_extended_key_obj")
        if native is None:
            polys = self.scheme.quadratic_key_polys(self) + self.poly
            ring = self.ring
            native = lib_rlwe.lib.mlwe_new_RNS_key_from_array(
                ffi.new("uint64_t[]", ring.N * len(polys)),
                ring.N,
                len(polys),
                ring.ell,
                ring.base,
                self.error_distribution.as_native(),
            )
            struct = ffi.cast("RNS_MLWE_Key", native)
            for i, p in enumerate(polys):
                ring.lib.arith_copy(
                    struct.ring, ffi.addressof(struct.s[i]), p.as_element()
                )
            self._extended_key_obj = native
        return native

    def extract_lwe_key(self) -> LWE_Key:
        from .lwe import LWE_Key

        lwe_coeffs = functools.reduce(operator.iadd, self.key, [])
        n = len(lwe_coeffs)
        return LWE_Key(
            ring=self.scheme.rings[0],
            key=lwe_coeffs,
            n=n,
            error_distribution=self.error_distribution,
        )


@dataclasses.dataclass(frozen=True)
class MLWE_PublicKey:
    """A public key of an `MLWE_Scheme`, made by
    :meth:`MLWE_Scheme.gen_public_key`.

    - ``rows``: ``scheme.r`` samples of zero under the secret key, in the
      NTT domain. They must not be modified.
    - ``error_distribution``: the distribution of the noise in the rows,
      and by default of the noise of the encryptions made with this key.
    - ``lvl``: the level the rows are at.
    """

    rows: list[MLWE]
    error_distribution: Distribution
    lvl: int


class MLWE_Set:
    def __init__(
        self,
        mlwe: Sequence[list[MLWE] | None] | None = None,
        gadget_params: GadgetParams | None = None,
        balanced: bool = True,
    ):
        """Wrap per-component gadget key arrays into a native key-switch key.

        ``gadget_params`` are those the arrays were generated with (see
        :class:`GadgetParams`, the RNS gadget by default); they travel with the
        key, since a key switch has to decompose the same way. ``balanced`` picks
        the digit the key switch takes (see :class:`MLWE_Scheme`).

        The key uses the samples in place, converted to the NTT domain: the
        set keeps them in `mlwe`, and they must not be modified afterwards.
        """
        if mlwe is None:
            return
        self.mlwe = mlwe
        self.dim = 2
        result_obj = ffi.new("void*[]", len(mlwe))
        # The native key borrows these arrays; they live as long as the set.
        self._arrays = []
        for j in range(len(mlwe)):
            # A ``None`` component is a NULL key-switch key: the matching
            # ciphertext component keeps its key and is copied through (used by
            # relinearization for the linear part of the product).
            component = mlwe[j]
            if component is None:
                result_obj[j] = ffi.NULL
                continue
            for x in component:
                x.to_NTT()
            array = ffi.new("void*[]", [i.obj for i in component])
            self._arrays.append(array)
            result_obj[j] = array
        # The key object copies the component-pointer array and carries the
        # accumulator the key switch computes in, allocated in the key's ring.
        self.gadget_params = (
            gadget_params if gadget_params is not None else GadgetParams()
        )
        self.balanced = balanced
        self.obj = lib_rlwe.lib.mlwe_new_RNS_ks_key(
            result_obj, len(mlwe), self.gadget_params.native(balanced)
        )

    def __del__(self) -> None:
        # Only a set built from samples owns a native key; a flattened one
        # holds a plain array of its children's keys.
        if getattr(self, "dim", None) == 2 and getattr(self, "obj", None):
            lib_rlwe.lib.free_mlwe_RNS_ks_key(self.obj)

    # Turn an array of n-D MLWE_Set into a (n+1)-D MLWE_set
    @staticmethod
    def flatten_array(array: list[MLWE_Set]):
        out = MLWE_Set()
        out.mlwe = []
        out.dim = array[0].dim + 1
        out.gadget_params = array[0].gadget_params
        out.balanced = array[0].balanced
        result_obj = ffi.new("void*[]", len(array))
        out._children = array  # type: ignore  # keep child MLWE_Set buffers alive
        for j in range(len(array)):
            out.mlwe.append(array[j].mlwe)
            result_obj[j] = ffi.cast("void *", array[j].obj)
        out.obj = result_obj
        return out


def _monomial(ring: RNSRing, exponent: int, minus_one: bool = False) -> RNSPolynomial:
    """``X^exponent`` (minus 1 with ``minus_one``) over ``ring``, transformed."""
    n = ring.N
    exponent %= 2 * n
    coeffs = [0] * n
    coeffs[exponent % n] = 1 if exponent < n else -1
    if minus_one:
        coeffs[0] -= 1
    monomial = Polynomial(ring).from_bigint_array(coeffs)
    monomial.to_NTT()
    return monomial


class MLWE:
    """A Module-LWE sample over ``ring`` at level ``lvl`` of its scheme:
    ``r`` mask components and the body, held natively in ``obj``."""

    #: The seed the mask was drawn from (`MLWE_Scheme.sample`), or None. Kept
    #: by copies only. An in-place change of the mask leaves it stale; writers
    #: check it against the mask before relying on it.
    seed: bytes | None = None

    def __init__(
        self,
        scheme: MLWE_Scheme,
        lvl: int | None = None,
        ring: RNSRing | None = None,
        rank: int | None = None,
        obj=None,
    ) -> None:
        if lvl is None:
            lvl = scheme.level_of_ring(ring, strict=False) if ring is not None else 0
        if ring is None:
            ring = scheme.rings[lvl]
        # Rank defaults to the scheme's module rank; an extended (non-relinearized)
        # product carries the larger MLWE_Scheme.extended_rank.
        self.r = rank if rank is not None else scheme.r
        if obj is None:
            obj = lib_rlwe.lib.mlwe_alloc_RNS_sample(
                ring.N, self.r, ring.mask, ring.base
            )
        else:
            # An adopted native sample, owned by this object from here on. Its
            # primes identify its ring, as the mask does everywhere in RNS.
            struct = ffi.cast("MLWE", obj)
            body = ffi.cast("RNS_Polynomial", struct.b.handle)
            if (
                struct.r != self.r
                or body.rns_mask != ring.mask
                or body.base != ring.base
            ):
                raise ValueError("the sample does not live over the ring at this rank")
        self.obj = obj
        self.ring = ring
        self.scheme = scheme
        self.repr = repr.empty  # also stamps the C-side domains, see the setter
        self.lvl = lvl
        # Marks an extended-rank product that still needs relinearization.
        self.is_extended = False

    @property
    def repr(self):
        """Which domain every component of this sample is in.

        Setting it stamps the same answer into the C structure. The generic
        kernels refuse to combine elements from different domains, so the two
        sides must not drift: this is the one place that writes either.
        """
        return self._repr

    @repr.setter
    def repr(self, value) -> None:
        self._repr = value
        struct = ffi.cast("MLWE", self.obj)
        domain = domain_of(value)
        for i in range(self.r):
            struct.a[i].domain = domain
        struct.b.domain = domain

    @property
    def ell(self) -> int:
        return self.ring.ell

    def new_like(
        self: CtT,
        lvl: int | None = None,
        ring: RNSRing | None = None,
        rank: int | None = None,
    ) -> CtT:
        """Allocates an empty ciphertext of the same concrete type as ``self``.

        Operations that derive a ciphertext allocate it here, so a subclass (e.g.
        ``CKKS_Ciphertext``) keeps its type and metadata. With neither ``lvl`` nor
        ``ring``, the result has ``self``'s ring (special primes included), level,
        rank and ``is_extended``; otherwise ``lvl`` defaults to ``self.lvl`` and
        ``ring`` and ``rank`` default as in :meth:`__init__`.
        """
        same_shape = lvl is None and ring is None
        if same_shape:
            ring = self.ring
            if rank is None:
                rank = self.r
        out = type(self)(
            self.scheme, lvl=self.lvl if lvl is None else lvl, ring=ring, rank=rank
        )
        if same_shape:
            out.is_extended = self.is_extended
        out._inherit(self)  # noqa: SLF001 - same class
        return out

    def _inherit(self, other: MLWE) -> None:
        """Copy subclass-specific metadata from ``other`` into a fresh ``self``.

        No-op for plain MLWE; subclasses that add fields (e.g. the CKKS scaling
        factor) override this so :meth:`new_like` carries them over.
        """

    def __del__(self) -> None:
        if hasattr(self, "obj") and self.obj:
            lib_rlwe.lib.free_mlwe_RNS_sample(self.obj)

    def to_NTT(self):
        if self.repr == repr.ntt:
            return
        lib_rlwe.lib.mlwe_RNSc_to_RNS(self.obj, self.obj)
        self.repr = repr.ntt

    def to_coeff(self):
        if self.repr == repr.coeff:
            return
        lib_rlwe.lib.mlwe_RNS_to_RNSc(self.obj, self.obj)
        self.repr = repr.coeff

    def multiply_poly(self, in_rlwe, in_poly):
        if in_rlwe.ring != in_poly.ring:
            raise ValueError("trying to mul things in different rings")
        if not (in_rlwe.repr == in_poly.repr == repr.ntt):
            raise ValueError("failed: not (in_rlwe.repr == in_poly.repr == repr.ntt)")
        lib_rlwe.lib.mlwe_RNS_mul_by_poly(self.obj, in_rlwe.obj, in_poly.as_element())
        self.repr = repr.ntt

    def multiply_by_monomial(self: CtT, exponent: int, minus_one: bool = False) -> CtT:
        """``self * X^exponent``, or ``self * (X^exponent - 1)`` with
        ``minus_one``, for any integer ``exponent`` (``X^N = -1``).

        The result has ``self``'s ring (special primes included), level, type
        and representation. In the coefficient domain the product is a signed
        shift, adding no noise beyond permuting it; in the NTT domain it is the
        pointwise product with the monomial's transform, which saves the two
        transforms a shift would need there.
        """
        out = self.new_like()
        if self.repr == repr.ntt:
            out.multiply_poly(self, _monomial(self.ring, exponent, minus_one))
            return out
        exponent %= 2 * self.ring.N
        if minus_one:
            lib_rlwe.lib.mlwe_RNSc_mul_by_xai_minus1(out.obj, self.obj, exponent)
        else:
            lib_rlwe.lib.mlwe_RNSc_mul_by_xai(out.obj, self.obj, exponent)
        out.repr = repr.coeff
        return out

    def multiply_scalar(self, in_rlwe, pointer_to_int_list):
        if self is not in_rlwe:
            lib_rlwe.lib.mlwe_copy_RNS_sample(self.obj, in_rlwe.obj)
        lib_rlwe.lib.mlwe_scale_RNS_mlwe_RNS(self.obj, pointer_to_int_list)
        self.repr = in_rlwe.repr

    def add_MLWE(self, in1, in2):
        if in1.repr != in2.repr:
            raise ValueError("failed: in1.repr != in2.repr")
        lib_rlwe.lib.mlwe_add_RNSc_sample(self.obj, in1.obj, in2.obj)
        self.repr = in1.repr

    def sub_MLWE(self, in1, in2):
        if in1.repr != in2.repr:
            raise ValueError("failed: in1.repr != in2.repr")
        lib_rlwe.lib.mlwe_sub_RNSc_sample(self.obj, in1.obj, in2.obj)
        self.repr = in1.repr

    def add_poly(self, in1: MLWE, in2: RNSPolynomial):
        if in1.ring != in2.ring:
            raise ValueError("trying to add things in different rings")
        if in1.repr != in2.repr:
            raise ValueError("failed: in1.repr != in2.repr")
        lib_rlwe.lib.mlwe_add_RNSc_polynomial(self.obj, in1.obj, in2.as_element())
        self.repr = in1.repr

    def sub_poly(self, in1, in2):
        if in1.repr != in2.repr:
            raise ValueError("failed: in1.repr != in2.repr")
        lib_rlwe.lib.mlwe_sub_RNSc_polynomial(self.obj, in1.obj, in2.as_element())
        self.repr = in1.repr

    def get_a_poly(self, j: int) -> RNSPolynomial:
        res = Polynomial(self.ring)
        self.ring.lib.polynomial_copy_RNS_polynomial(res.obj, self.obj_a_i(j))
        res.repr = self.repr
        return res

    def get_b_poly(self) -> RNSPolynomial:
        res = Polynomial(self.ring)
        self.ring.lib.polynomial_copy_RNS_polynomial(res.obj, self.obj_b())
        res.repr = self.repr
        return res

    def get_a_digit(self, j: int, i: int) -> RNSPolynomial:
        if i != 0:
            raise NotImplementedError(f"digit {i}; only the base limb is reduced")
        res = Polynomial(self.ring)
        # polynomial_RNSc_mod_reduce(out, in); reduces to the base RNS limb.
        lib_rlwe.lib.polynomial_RNSc_mod_reduce(res.obj, self.obj_a_i(j))
        res.repr = repr.coeff
        return res

    def get_b_digit(self, i: int) -> RNSPolynomial:
        if i != 0:
            raise NotImplementedError(f"digit {i}; only the base limb is reduced")
        res = Polynomial(self.ring)
        lib_rlwe.lib.polynomial_RNSc_mod_reduce(res.obj, self.obj_b())
        res.repr = repr.coeff
        return res

    def obj_a_i(self, j):
        # self.obj points to MLWE { a, b, r, ring }; a[j] is an ArithElement,
        # and `handle` is the representation behind it.
        return ffi.cast("MLWE", self.obj).a[j].handle

    def obj_b(self):
        return ffi.cast("MLWE", self.obj).b.handle

    @classmethod
    def from_components(
        cls: type[CtT],
        scheme: MLWE_Scheme,
        a: Sequence[RNSPolynomial],
        b: RNSPolynomial,
        lvl: int | None = None,
    ) -> CtT:
        """The sample with mask ``a`` (one polynomial per component) and body
        ``b``, all over one ring: a level of ``scheme``, or another ring of it
        such as a special one. The polynomials are copied (into the NTT
        domain), so they may be temporaries; the rank is ``len(a)``.
        ``lvl`` defaults to the ring's level, ``-1`` for a ring that is none.
        """
        ring = b.ring
        for p in a:
            if p.ring.mask != ring.mask or p.ring.base != ring.base:
                raise ValueError("every component must be over the body's ring")
        out = cls(scheme, lvl=lvl, ring=ring, rank=len(a))
        targets = [out.obj_a_i(j) for j in range(len(a))] + [out.obj_b()]
        for target, p in zip(targets, [*a, b], strict=True):
            if p.repr != repr.ntt:
                p = p.copy()
                p.to_NTT()
            ring.lib.polynomial_copy_RNS_polynomial(target, p.obj)
        out.repr = repr.ntt
        return out

    def copy(self):
        res = self.new_like()
        lib_rlwe.lib.mlwe_copy_RNS_sample(res.obj, self.obj)
        res.repr = self.repr
        res.seed = self.seed
        return res

    def copy_from(self, other: MLWE):
        lib_rlwe.lib.mlwe_copy_RNS_sample(self.obj, other.obj)
        self.repr = other.repr
        self.seed = other.seed

    def round_division(
        self: CtT,
        ring: RNSRing | None = None,
        lvl: int | None = None,
        n_threads: int = 0,
    ) -> CtT:
        """Round-divide the ciphertext down into a smaller (quotient) ring.

        The destination is given either as ``ring`` or as a level index ``lvl``
        into ``scheme.rings`` (exactly one must be supplied). The dropped primes
        are those in the current ring but not the destination. Afterwards
        ``self.lvl`` is set to the destination's index in ``scheme.rings`` (its
        level), not its prime count.
        """
        if ring is None == lvl is None:
            raise ValueError("provide exactly one of ring or lvl")
        if lvl is None:
            if ring is None:
                raise ValueError("failed: ring is None")
            lvl = self.scheme.level_of_ring(ring)
        else:
            ring = self.scheme.rings[lvl]
        if not (ring.is_quotient_ring(self.ring)):
            raise ValueError("destination must be a quotient of the current ring")
        with local_num_threads(n_threads):
            self.to_coeff()
            lib_rlwe.lib.mlwe_round_division(self.obj, ring.arith_ring)
        self.lvl = lvl
        self.ring = ring
        return self

    def mod_reduce(
        self: CtT, ring: RNSRing | None = None, lvl: int | None = None
    ) -> CtT:
        """Reduces the ciphertext into a smaller (quotient) ring, in place.

        Drops the primes the destination lacks without dividing the value, unlike
        :meth:`round_division`: the linear decryption is kept modulo the smaller
        modulus only. Give ``ring`` or ``lvl``; the domain is kept.
        """
        if ring is None == lvl is None:
            raise ValueError("provide exactly one of ring or lvl")
        if lvl is None:
            lvl = self.scheme.level_of_ring(cast("RNSRing", ring))
        ring = self.scheme.rings[lvl]
        if not ring.is_quotient_ring(self.ring):
            raise ValueError("destination must be a quotient of the current ring")
        lib_rlwe.lib.mlwe_mod_reduce(self.obj, ring.arith_ring)
        self.lvl = lvl
        self.ring = ring
        return self

    def __copy__(self):
        return self.copy()

    def _base_extend_cond(self, other: RNSPolynomial):
        if other.ring != self.ring:
            res = other.base_extend(self.ring)
            res.to_NTT()
            return res
        return other

    def __add__(self, other):
        if type(other) is int:
            if other == 0:
                return self.copy()
            else:
                raise NotImplementedError
        if self.repr != other.repr:
            self.to_NTT()
            other.to_NTT()
        res = self.new_like()
        if isinstance(other, MLWE):
            res.add_MLWE(self, other)
        if isinstance(other, RNSPolynomial):
            res.add_poly(self, other)
        return res

    def __iadd__(self, other):
        if type(other) is int:
            if other == 0:
                return self
            else:
                raise NotImplementedError
        if self.repr != other.repr:
            self.to_NTT()
            other.to_NTT()
        if isinstance(other, MLWE):
            self.add_MLWE(self, other)
        if isinstance(other, RNSPolynomial):
            self.add_poly(self, other)
        return self

    def __sub__(self, other) -> MLWE:
        if type(other) is int:
            if other == 0:
                return self.copy()
            else:
                raise NotImplementedError
        if self.repr != other.repr:
            self.to_NTT()
            other.to_NTT()
        res = self.new_like()
        if isinstance(other, MLWE):
            res.sub_MLWE(self, other)
        if isinstance(other, RNSPolynomial):
            res.sub_poly(self, other)
        return res

    def __isub__(self, other):
        if type(other) is int:
            if other == 0:
                return self
            else:
                raise NotImplementedError
        if self.repr != other.repr:
            self.to_NTT()
            other.to_NTT()
        if isinstance(other, MLWE):
            self.sub_MLWE(self, other)
        if isinstance(other, RNSPolynomial):
            self.sub_poly(self, other)
        return self

    def __mul__(self, other) -> MLWE:
        if isinstance(other, RNSPolynomial):
            res = self.new_like()
            if other.ring != self.ring:
                if not (other.ring.is_quotient_ring(self.ring)):
                    raise ValueError(
                        "failed: not (other.ring.is_quotient_ring(self.ring))"
                    )
                other_sr = other.base_extend(self.ring)
            else:
                other_sr = other
            self.to_NTT()
            other_sr.to_NTT()
            res.multiply_poly(self, other_sr)
        elif type(other).__name__ == "MGSW":
            return other * self
        elif isinstance(other, MLWE):
            if self.scheme.rlk is None:
                raise ValueError("Relinearization key (rlk) must be set in the scheme")
            return self.scheme.multiply(self, other, self.scheme.rlk)
        else:  # assuming other is a pointer to int
            res = self.new_like()
            res.multiply_scalar(self, other)
        return res

    def __rmul__(self, other):
        return self.__mul__(other)

    def __radd__(self, other):
        return self.__add__(other)


MLWE_Scheme.ciphertext_type = MLWE
