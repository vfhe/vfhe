# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import collections
import dataclasses
import math
from typing import TYPE_CHECKING, Any, cast

from vfhe.arith import (
    ComplexPolynomial,
    ComplexRing,
    RNSPolynomial,
    RNSRing,
    repr,
)
from vfhe.mlwe.mlwe import (
    MLWE,
    IntegerMatrix,
    MLWE_Key,
    MLWE_Scheme,
    MLWE_Set,
    SchemeParameters,
)
from vfhe.util.bindings import ffi

from .linear_transform import apply_block_matrix

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from vfhe.arith import SubringMatrix
    from vfhe.mlwe import PlaintextMatrix

    from .linear_transform import CKKS_LinearTransform


class CKKS_Scheme(MLWE_Scheme):
    def __init__(
        self,
        rings: list[RNSRing] | RNSRing,
        scaling_factor: float = 2**30,
        module_rank: int = 1,
        special_primes: int = 0,
        special_rings: list[RNSRing] | None = None,
        balanced: bool = True,
    ):
        """Create a CKKS scheme.

        ``rings`` is either a single :class:`RNSRing` (the level chain is derived
        automatically) or an explicit list of per-level rings paired with
        ``special_rings`` when ``special_primes > 0`` -- e.g. non-nested levels
        for rational rescaling. See :class:`MLWE_Scheme` for both modes, and
        for ``balanced``.
        """
        super().__init__(
            rings,
            special_primes=special_primes,
            special_rings=special_rings,
            module_rank=module_rank,
            balanced=balanced,
        )
        self.scaling_factor = scaling_factor
        self.complex_ring = ComplexRing(self.ring.N // 2)

    @property
    def parameters(self) -> SchemeParameters:
        return dataclasses.replace(super().parameters, extra=(self.scaling_factor,))

    def encode(
        self,
        values: Sequence[complex | float],
        *,
        ring: RNSRing | None = None,
        scale: float | None = None,
    ) -> RNSPolynomial:
        """Encodes complex values into a plaintext polynomial.

        ``len(values)`` must divide ``N/2``; fewer values are repeated to fill the
        slots (sparse packing), and ``decode(..., slots=len(values))`` reads them
        back. ``ring`` is the plaintext's ring (default: level 0's) and ``scale``
        multiplies the values (default: ``scaling_factor``). A contiguous buffer
        of complex doubles (a numpy ``complex128`` array) is read in place.
        """
        return self.encode_batch([values], ring=ring, scale=scale)[0]

    def encode_batch(
        self,
        values: Sequence[Sequence[complex | float]],
        *,
        ring: RNSRing | None = None,
        scale: float | None = None,
        n_threads: int = 0,
    ) -> list[RNSPolynomial]:
        """:meth:`encode` of each of ``values``, in one native call."""
        return self._encode_rotated(values, None, ring, scale, n_threads)

    def _encode_rotated(
        self,
        values: Sequence[Sequence[complex | float]],
        shifts: Sequence[int] | None,
        ring: RNSRing | None,
        scale: float | None,
        n_threads: int,
    ) -> list[RNSPolynomial]:
        """:meth:`encode_batch`, with ``values[k]`` rotated left by ``shifts[k]``
        slots first."""
        ring = self.ring if ring is None else ring
        if ring.N != self.ring.N:
            raise ValueError(
                f"Expected a ring of dimension {self.ring.N}, got {ring.N}"
            )
        polys = self.complex_ring.values_ifft_scale_round_to_RNS_batch(
            values,
            ring,
            self.scaling_factor if scale is None else scale,
            shifts,
            n_threads,
        )
        for poly in polys:
            # Restrict the RNS mask of the encoded polynomial to the primes of `ring`
            ffi.cast("RNS_Polynomial", poly.obj).rns_mask = ring.mask
        return polys

    def decode(
        self,
        poly: RNSPolynomial,
        scaling_factor: float | None = None,
        *,
        slots: int | None = None,
    ) -> list[complex]:
        """Decodes a plaintext polynomial into its slot values, divided by
        ``scaling_factor`` (default: the scheme's).

        Returns all ``N/2`` slots, or the first ``slots`` (a divisor of ``N/2``) of
        a sparsely packed message. Exact over any number of primes, and cheapest
        over few, which is how :meth:`decrypt` returns plaintexts.
        """
        if scaling_factor is None:
            scaling_factor = self.scaling_factor
        N = poly.ring.N
        half = N // 2
        if slots is not None and (slots < 1 or half % slots):
            raise ValueError(f"slots must divide {half}, got {slots}")
        poly.to_coeff()
        c_poly = ComplexPolynomial(self.complex_ring)
        # The scaled coefficients are already the complex polynomial's
        # [real | imaginary] layout.
        self.ring.lib.polynomial_RNSc_to_centered_doubles(
            c_poly.obj, poly.obj, 1.0 / scaling_factor
        )
        c_poly.FFT()
        # As (real, imaginary) pairs, cffi builds the Python complex values.
        pairs = ffi.new("double[]", N)
        self.ring.lib.complex_poly_to_interleaved(pairs, c_poly.obj, half)
        return ffi.unpack(
            ffi.cast("double _Complex *", pairs), half if slots is None else slots
        )

    def encrypt(self, message: RNSPolynomial, key: MLWE_Key) -> CKKS_Ciphertext:
        """Encrypts a plaintext polynomial message under the given MLWE key."""
        out = CKKS_Ciphertext(self)
        self.sample(message, key, out=out)
        return out

    def encrypt_batch(
        self, messages: Sequence[RNSPolynomial], key: MLWE_Key, n_threads: int = 0
    ) -> list[CKKS_Ciphertext]:
        """:meth:`encrypt` of each of ``messages``, in one native call.

        Every ciphertext has a fresh mask and noise of its own, as from
        :meth:`encrypt`, and they do not depend on the thread count (see
        :meth:`MLWE_Scheme.sample_batch`). They come back in the NTT domain.
        """
        return cast(
            "list[CKKS_Ciphertext]", self.sample_batch(messages, key, 0, n_threads)
        )

    def decrypt(
        self,
        ciphertext: MLWE,
        key: MLWE_Key,
        *,
        message_bound: float | None = None,
        drop: bool = True,
    ) -> RNSPolynomial:
        """Decrypts a ciphertext into its plaintext polynomial.

        To keep decoding cheap, the plaintext is returned over the fewest primes
        that hold it: the lowest level (a quotient of the ciphertext's ring) whose
        modulus exceeds ``2 * delta * message_bound``. ``message_bound`` bounds the
        slots' magnitude; by default it is what the smallest level holds at the
        scheme's scaling factor, so ordinary ciphertexts drop to that level and
        those with a larger ``delta`` (e.g. unrescaled products) stay higher. A
        level with less than two bits above the scaling factor cannot hold a
        message and does not count as the smallest.
        ``drop=False`` keeps every prime.
        """
        if not drop:
            return self.linear_decrypt(ciphertext, key)
        delta = getattr(ciphertext, "delta", self.scaling_factor)
        target = self._decryption_ring(ciphertext.ring, delta, message_bound)
        return self.linear_decrypt(ciphertext, key, ring=target)

    def _decryption_ring(
        self, ring: RNSRing, delta: float, message_bound: float | None
    ) -> RNSRing:
        """The quotient of ``ring`` among the scheme's levels with the fewest primes
        whose modulus holds a plaintext of size ``delta * message_bound``.
        """
        if message_bound is None:
            # What the smallest level that has room holds at the scheme's
            # scale, one bit spare.
            scale_bits = math.log2(self.scaling_factor)
            room = [math.log2(math.prod(r.primes)) - scale_bits - 2 for r in self.rings]
            bound_bits = min((b for b in room if b >= 0), default=max(room))
        else:
            bound_bits = math.log2(message_bound)
        needed_bits = 1 + math.log2(delta) + bound_bits
        best, best_ell = ring, ring.ell
        for candidate in self.rings:
            if (
                candidate.ell < best_ell
                and candidate.is_quotient_ring(ring)
                and math.log2(math.prod(candidate.primes)) >= needed_bits
            ):
                best, best_ell = candidate, candidate.ell
        return best

    def rotate(
        self,
        ciphertext: CKKS_Ciphertext,
        k: int,
        ksk: MLWE_Set | list[MLWE_Set],
        n_threads: int = 0,
    ) -> CKKS_Ciphertext:
        """Rotates the slots of the ciphertext by k steps."""
        return self.automorphism(ciphertext, self.rotation_generator(k), ksk, n_threads)

    def gen_rotation_key(
        self, key: MLWE_Key, k: int, n_threads: int = 0
    ) -> MLWE_Set | list[MLWE_Set]:
        """Generates the rotation key (automorphism key-switching key) for rotation
        by k slots."""
        return self.gen_ksk_automorphism(
            key, key, self.rotation_generator(k), n_threads=n_threads
        )

    def rotation_generator(self, k: int) -> int:
        """The Galois element ``5^k mod 2N`` that rotates the slots by ``k``
        steps; 5 has order ``N/2``, so ``k`` is taken mod ``N/2``."""
        N = self.ring.N
        return pow(5, k % (N // 2), 2 * N)

    def multiply_plain(
        self,
        ciphertext: CKKS_Ciphertext,
        plaintext: RNSPolynomial,
        scale: float | None = None,
    ) -> CKKS_Ciphertext:
        """Multiplies by a plaintext, without rescaling.

        ``scale`` is the plaintext's encoding scale (default: ``scaling_factor``; 1
        for an unscaled plaintext such as a monomial). The result's ``delta`` is the
        ciphertext's times ``scale``, so several products can be summed before one
        :meth:`rescale`.
        """
        prod = cast("CKKS_Ciphertext", MLWE.__mul__(ciphertext, plaintext))
        prod.delta = ciphertext.delta * (
            self.scaling_factor if scale is None else scale
        )
        return prod

    def multiply_plain_batch(
        self,
        cts: Sequence[CKKS_Ciphertext],
        plaintexts: Sequence[RNSPolynomial],
        n_threads: int = 0,
        *,
        lvl: int | None = None,
        scale: float | None = None,
    ) -> list[CKKS_Ciphertext]:
        """:meth:`multiply_plain` of each ``cts[i]`` by ``plaintexts[i]``.

        ``scale`` is the encoding scale of every plaintext. Not rescaled, unless
        ``lvl`` is given: each product is then rescaled to that level, whose
        ring must be a quotient of the ciphertexts'.
        """
        scale = self.scaling_factor if scale is None else scale
        dropped = 1
        if lvl is not None and cts:
            kept = self.rings[lvl].primes
            dropped = math.prod(p for p in cts[0].ring.primes if p not in kept)
        outs = super().multiply_plain_batch(cts, plaintexts, n_threads, lvl=lvl)
        for out, c in zip(outs, cts, strict=True):
            out.delta = c.delta * scale / dropped
        return outs

    def linear_combination(
        self,
        cts: Sequence[CKKS_Ciphertext],
        coefficients: Sequence[RNSPolynomial],
        scale: float | None = None,
    ) -> CKKS_Ciphertext:
        """``sum_i coefficients[i] * cts[i]``, without rescaling.

        The ciphertexts must share one ``delta``, and the coefficients must all be
        encoded at ``scale`` (default: ``scaling_factor``).
        """
        outs = self.linear_combinations(cts, [coefficients], n_threads=1, scale=scale)
        return outs[0]

    def linear_combinations(
        self,
        cts: Sequence[CKKS_Ciphertext],
        rows: Sequence[Sequence[RNSPolynomial | None]]
        | PlaintextMatrix
        | IntegerMatrix,
        n_threads: int = 0,
        *,
        scale: float | None = None,
    ) -> list[CKKS_Ciphertext]:
        """One :meth:`linear_combination` of ``cts`` per row of coefficients.
        ``None`` skips a term. With an `IntegerMatrix` the weights are
        integers, not encoded at a scale: the outputs keep the ciphertexts'
        scaling factor, and `scale` must be None.
        """
        if any(c.delta != cts[0].delta for c in cts):
            raise ValueError("the ciphertexts must share one scaling factor")
        if isinstance(rows, IntegerMatrix) and scale is not None:
            raise ValueError("integer weights have no scale")
        outs = super().linear_combinations(cts, rows, n_threads)
        if isinstance(rows, IntegerMatrix):
            delta = cts[0].delta
        else:
            delta = cts[0].delta * (self.scaling_factor if scale is None else scale)
        for out in outs:
            out.delta = delta
        return outs

    def block_linear_combinations(
        self,
        cts: Sequence[CKKS_Ciphertext],
        blocks: Sequence[Sequence[PlaintextMatrix | SubringMatrix | None]],
        n_threads: int = 0,
        *,
        scale: float | None = None,
    ) -> list[CKKS_Ciphertext]:
        """Multiplies a matrix made of blocks of plaintexts by the vector ``cts``,
        as `MLWE_Scheme.block_linear_combinations` does, and sets the results'
        scaling factor.

        As for :meth:`linear_combinations`, the ciphertexts must share one
        ``delta``, and ``scale`` is the one the plaintexts were encoded at
        (default: ``scaling_factor``). The results' ``delta`` is their product.
        """
        if any(c.delta != cts[0].delta for c in cts):
            raise ValueError("the ciphertexts must share one scaling factor")
        outs = super().block_linear_combinations(cts, blocks, n_threads)
        for out in outs:
            out.delta = cts[0].delta * (self.scaling_factor if scale is None else scale)
        return outs

    def linear_transforms(
        self,
        cts: Sequence[CKKS_Ciphertext],
        rows: Sequence[Sequence[CKKS_LinearTransform | None]],
        ksks: Mapping[int, MLWE_Set | list[MLWE_Set]],
        n_threads: int = 0,
    ) -> list[CKKS_Ciphertext]:
        """Applies a block matrix of linear transforms to the vector ``cts``.

        Returns one ciphertext per row, ``sum_k rows[r][k].apply(cts[k])``, not
        rescaled. ``None`` stands for a zero block. For example::

            scheme.linear_transforms([x, y], [[A, B]], ksks)  # [A x + B y]
            scheme.linear_transforms([x, y], [[A, None], [None, B]], ksks)
            # [A x, B y]

        This takes fewer key switches than one ``apply`` per block, because all
        the rows share the baby rotations of an input, and all the terms of a row
        share its giant rotations. With ``R`` rows and ``K`` ciphertexts, they are
        fewest for ``baby_steps`` near ``sqrt(R * n / K)``.

        ``ksks[s]`` is the key that rotates by ``s`` slots (`gen_rotation_key`),
        for every ``s`` in the transforms' `CKKS_LinearTransform.rotations`.

        The transforms must share one size, level and ``baby_steps``, and the
        ciphertexts be at that level. Within a row, ``cts[k].delta *
        rows[r][k].scale`` must be the same for every term; it is the ``delta`` of
        the result.
        """
        return apply_block_matrix(self, cts, rows, ksks, n_threads)

    def conjugate(
        self,
        ciphertext: CKKS_Ciphertext,
        ksk: MLWE_Set | list[MLWE_Set],
        n_threads: int = 0,
    ) -> CKKS_Ciphertext:
        """Conjugates every slot."""
        return self.automorphism(ciphertext, 2 * self.N - 1, ksk, n_threads)

    def gen_conjugation_key(
        self, key: MLWE_Key, n_threads: int = 0
    ) -> MLWE_Set | list[MLWE_Set]:
        """Generates the key-switching key :meth:`conjugate` needs."""
        return self.gen_ksk_automorphism(key, key, 2 * self.N - 1, n_threads=n_threads)

    def rescale(
        self, ciphertext: CKKS_Ciphertext, n_threads: int = 0
    ) -> CKKS_Ciphertext:
        """Rescale down one level: move the next ring in the chain of rings.

        Levels start at 0 and grow as primes are consumed, so a rescale
        increments ``lvl``. The destination ring is taken from ``self.rings``.
        When the next level's ring is not a quotient of the current one, this
        is :meth:`rational_rescale`.

        Each component ``c`` becomes ``round(c / q_drop)`` modulo the next
        level's modulus, where ``q_drop`` is the product of the primes the
        next level drops and the rounding is to the nearest integer. In
        other words, the result is ``(c - r) / q_drop``, with ``r`` the
        centered residue of ``c`` modulo ``q_drop``, so
        ``|r| <= (q_drop - 1)/2``. For example, with ``q_drop = 7``,
        ``c = 10`` becomes 1 and ``c = 11`` becomes 2. The primes are divided
        one at a time, each after adding half of it; for odd primes this
        gives the same rounding whatever their order.
        """
        lvl = ciphertext.lvl
        next_lvl = lvl + 1
        if not (next_lvl < len(self.rings)):
            raise ValueError("no lower level to rescale into")

        current_ring = ciphertext.ring
        next_ring = self.rings[next_lvl]
        if not next_ring.is_quotient_ring(current_ring):
            return self.rational_rescale(ciphertext, n_threads)

        dropped = math.prod(p for p in current_ring.primes if p not in next_ring.primes)
        ciphertext.round_division(lvl=next_lvl, n_threads=n_threads)
        ciphertext.delta = ciphertext.delta / dropped
        return ciphertext

    def rescale_batch(
        self, cts: Sequence[CKKS_Ciphertext], n_threads: int = 0
    ) -> list[CKKS_Ciphertext]:
        """:meth:`rescale` of each ciphertext (distinct, at one level).

        In place like :meth:`rescale`, except on non-nested chains, where
        :meth:`rational_rescale_batch` returns new ciphertexts.
        """
        if not cts:
            return []
        lvl = cts[0].lvl
        if any(c.lvl != lvl or c.ring != cts[0].ring for c in cts):
            raise ValueError("the ciphertexts must share a level")
        if not lvl + 1 < len(self.rings):
            raise ValueError("no lower level to rescale into")
        current_ring, next_ring = cts[0].ring, self.rings[lvl + 1]
        if not next_ring.is_quotient_ring(current_ring):
            return self.rational_rescale_batch(cts, n_threads)
        dropped = math.prod(p for p in current_ring.primes if p not in next_ring.primes)
        self.round_division_batch(cts, lvl + 1, n_threads)
        for c in cts:
            c.delta = c.delta / dropped
        return list(cts)

    def multiply(
        self,
        in1: CKKS_Ciphertext,
        in2: MLWE,
        ksk: MLWE_Set | list[MLWE_Set] | None = None,
        n_threads: int = 0,
    ) -> CKKS_Ciphertext:
        """:meth:`MLWE_Scheme.multiply` (not rescaled), with ``delta`` set to the
        product of the operands'.
        """
        out = super().multiply(in1, in2, ksk, n_threads)
        out.delta = in1.delta * cast("CKKS_Ciphertext", in2).delta
        return out

    def multiply_batch(
        self,
        lhs: Sequence[CKKS_Ciphertext],
        rhs: Sequence[MLWE],
        ksk: MLWE_Set | list[MLWE_Set] | None = None,
        n_threads: int = 0,
        *,
        lvl: int | None = None,
    ) -> list[CKKS_Ciphertext]:
        """``lhs[i] * rhs[i]`` for every ``i``, relinearized with ``ksk``.

        Not rescaled, unless ``lvl`` is given: each product is then rescaled to
        that level, whose ring must be a quotient of the operands'.
        """
        dropped = 1
        if lvl is not None and lhs:
            kept = self.rings[lvl].primes
            dropped = math.prod(p for p in lhs[0].ring.primes if p not in kept)
        outs = super().multiply_batch(lhs, rhs, ksk, n_threads, lvl=lvl)
        for out, a, b in zip(outs, lhs, rhs, strict=True):
            out.delta = a.delta * cast("CKKS_Ciphertext", b).delta / dropped
        return outs

    def product(
        self, cts: Sequence[CKKS_Ciphertext], n_threads: int = 0
    ) -> CKKS_Ciphertext:
        """The product of ``cts``, computed as a balanced binary tree.

        The tree is ``ceil(log2(n))`` multiplications deep, one level of the chain
        each, instead of ``n - 1``. Each product is relinearized with :attr:`rlk`
        and rescaled. When a tree level has an odd count, its last factor is carried
        down a level unmultiplied (:meth:`MLWE.mod_reduce`, on a copy), which needs
        nested levels unless ``n`` is a power of two.
        """
        n = len(cts)
        if n == 0:
            raise ValueError("expected at least one factor")
        if self.rlk is None:
            raise ValueError("the product needs the relinearization key (rlk)")
        lvl = cts[0].lvl
        depth = (n - 1).bit_length()
        if lvl + depth >= len(self.rings):
            raise ValueError(f"{n} factors need {depth} levels below level {lvl}")
        if n & (n - 1) and not all(
            self.rings[k + 1].is_quotient_ring(self.rings[k])
            for k in range(lvl, lvl + depth)
        ):
            raise ValueError(
                f"{n} factors is not a power of two, which needs nested levels "
                "to carry the odd factor down"
            )
        layer = list(cts)
        if n == 1:
            return layer[0].copy()
        while len(layer) > 1:
            carry = layer[-1] if len(layer) % 2 else None
            lhs, rhs = layer[0::2][: len(layer) // 2], layer[1::2]
            next_lvl = layer[0].lvl + 1
            if self.rings[next_lvl].is_quotient_ring(layer[0].ring):
                layer = self.multiply_batch(lhs, rhs, self.rlk, n_threads, lvl=next_lvl)
            else:
                products = self.multiply_batch(lhs, rhs, self.rlk, n_threads)
                layer = self.rescale_batch(products, n_threads)
            if carry is not None:
                layer.append(carry.copy().mod_reduce(lvl=layer[0].lvl))
        return layer[0]

    def rational_rescale(
        self, ct: CKKS_Ciphertext, n_threads: int = 0, *, lvl: int | None = None
    ) -> CKKS_Ciphertext:
        """Rescale to level ``lvl``, by default the one after ``ct``'s, when its
        ring need not be a quotient of ``ct``'s.

        Each component ``c`` is lifted into the ring holding both levels'
        primes as ``P_l * c``, where ``P_l`` is the product of the primes the
        new level adds. That value is divided as in :meth:`rescale` by
        ``q_drop``, the product of the current level's primes that the new
        level lacks. The result is ``round(P_l * c / q_drop)`` modulo the new
        level's modulus, that is ``(P_l * c - r) / q_drop`` with ``r`` the
        centered residue of ``P_l * c`` modulo ``q_drop``
        (``|r| <= (q_drop - 1)/2``).

        The scaling factor is multiplied by ``P_l / q_drop``, the ratio of the
        two moduli. A level with a much smaller modulus therefore leaves too
        small a scale for the message: reduce ``ct`` to a level of similar size
        first (:meth:`MLWE.mod_reduce`). The new modulus may also be the larger.

        With ``lvl`` given, ``ct`` may belong to another scheme, with other
        primes, over the same ``N``, ``split_degree`` and module rank. For
        example, ``other.rational_rescale(ct, lvl=2)`` moves ``ct`` to level 2
        of ``other``. The two schemes' keys must be the same secret, which is not
        checked: a ciphertext does not know its key.

        Returns a new ciphertext, of this scheme, and leaves ``ct`` in the
        coefficient domain.
        """
        return self.rational_rescale_batch([ct], n_threads, lvl=lvl)[0]

    def rational_rescale_batch(
        self,
        cts: Sequence[CKKS_Ciphertext],
        n_threads: int = 0,
        *,
        lvl: int | None = None,
    ) -> list[CKKS_Ciphertext]:
        """:meth:`rational_rescale` of each ciphertext, all at one level, in
        one native call."""
        if not cts:
            return []
        level, start_ring = cts[0].lvl, cts[0].ring
        if any(c.lvl != level or c.ring != start_ring for c in cts):
            raise ValueError("the ciphertexts must share a level")
        if lvl is None:
            if any(c.scheme is not self and c.scheme != self for c in cts):
                raise ValueError("a ciphertext of another scheme needs a level, lvl")
            if not (level < len(self.rings) - 1):
                raise ValueError("Cannot rescale a ciphertext at the last level")
            lvl = level + 1
        elif not 0 <= lvl < len(self.rings):
            raise ValueError(f"the scheme has no level {lvl}")
        elif any(c.scheme.r != self.r for c in cts):
            raise ValueError("the schemes must have the same module rank")
        end_ring = self.rings[lvl]

        # The native call converts its inputs in place, which is only safe for
        # one used once in it; the others are converted here.
        uses = collections.Counter(map(id, cts))
        for ct in cts:
            if uses[id(ct)] > 1:
                ct.to_coeff()
        # Rescaling to a ring that is not a quotient of the current one needs a
        # ring holding both sets of primes to move through: each ciphertext is
        # lifted there, scaled by the primes it gains, then divided by the
        # primes the new level does not keep.
        union_ring = start_ring.union(end_ring)
        rescaled = [ct.new_like(lvl=-1, ring=union_ring, rank=ct.r) for ct in cts]
        self.ring.lib.mlwe_scaled_lift_round_division_batch(
            ffi.new("void *[]", [res.obj for res in rescaled]),
            ffi.new("void *[]", [ct.obj for ct in cts]),
            end_ring.arith_ring,
            len(cts),
            n_threads,
        )
        for res, ct in zip(rescaled, cts, strict=True):
            ct.repr = repr.coeff
            res.repr = repr.coeff
            res.scheme = self
            res.lvl = lvl
            res.ring = end_ring
            res.is_extended = ct.is_extended

        # Calculate scaling factor change
        primes_start = start_ring.primes
        primes_end = end_ring.primes
        p_val = math.prod([p for p in primes_end if p not in primes_start])
        q_val = math.prod([q for q in primes_start if q not in primes_end])
        for res, ct in zip(rescaled, cts, strict=True):
            # The products alone can exceed what a float holds.
            res.delta = ct.delta * (p_val / q_val)
        return rescaled


class CKKS_Ciphertext(MLWE):
    """A CKKS ciphertext: an `MLWE` sample carrying its scale ``delta``, which
    multiplication raises and `rescale` lowers."""

    scheme: CKKS_Scheme  # narrows MLWE.scheme for the CKKS-only members

    def __init__(
        self,
        scheme: CKKS_Scheme,
        lvl: int | None = None,
        ring: RNSRing | None = None,
        rank: int | None = None,
        obj: Any = None,
    ):
        super().__init__(scheme, lvl=lvl, ring=ring, rank=rank, obj=obj)
        self.delta = scheme.scaling_factor

    def _inherit(self, other: MLWE) -> None:
        # Keep the actual scaling factor of the ciphertext this one was derived
        # from; operations that change it (mul, rescale) set it themselves.
        if isinstance(other, CKKS_Ciphertext):
            self.delta = other.delta

    def rescale(self) -> CKKS_Ciphertext:
        return self.scheme.rescale(self)

    def __mul__(self, other) -> CKKS_Ciphertext:
        if isinstance(other, CKKS_Ciphertext):
            if not (self.scheme == other.scheme):
                raise ValueError("Cannot multiply ciphertexts from different schemes")
            if not (self.ell == other.ell):
                raise ValueError("Cannot multiply ciphertexts at different levels")

            base_prod = super().__mul__(other)
            prod = CKKS_Ciphertext(self.scheme, lvl=base_prod.lvl)
            prod.copy_from(base_prod)
            prod.delta = self.delta * other.delta

            return self.scheme.rescale(prod)
        elif isinstance(other, RNSPolynomial):
            return self.scheme.rescale(self.scheme.multiply_plain(self, other))
        else:
            base_prod = super().__mul__(other)
            prod = CKKS_Ciphertext(self.scheme, lvl=base_prod.lvl)
            prod.copy_from(base_prod)
            prod.delta = self.delta
            return prod


CKKS_Scheme.ciphertext_type = CKKS_Ciphertext
