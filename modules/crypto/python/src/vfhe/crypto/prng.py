# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The library's randomness, and the only randomness the library uses.

There are two sources, exposed here as two objects. Which one to use is a
question of correctness, not of speed:

- `entropy` (`EntropyPRNG`) gives fresh random values. Use it for secrets:
  keys, noise, masks, anything an adversary must not guess.
- `seeded` (`SeededPRNG`) gives values that are computed from a seed the
  caller passes, so anyone with the seed computes the same values. Use it
  where another party must recompute a value from data it already has, for
  instance a challenge of a Fiat-Shamir transcript.

Both are single objects of this module over state kept in C (`c/src/prng.c`).
The classes exist to document and type the methods, not to be instantiated
by callers. Both can be used from any number of threads at once.

**Deterministic mode.** By default `entropy` starts from the hardware
(RDRAND, or the operating system's generator). `entropy.seed(seed)` puts the
library in *deterministic mode*: from then on every value drawn from
`entropy`, and so every key and every noise sample of the library, is
computed from that seed and is the same on every run. `entropy.clear_seed()`
leaves the mode. `seeded` is not affected by the mode, since each of its
calls takes its own seed.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from vfhe.util.bindings import ffi, lib

if TYPE_CHECKING:
    from collections.abc import Iterator

#: The number of 64-bit integers `EntropyPRNG.seed_words` returns.
SEED_WORDS = 4

#: The length of a seed in bytes. A seed is what a uniform vector, table
#: or mask is expanded from; the native expanders absorb this many bytes.
SEED_BYTES = 8 * SEED_WORDS


class EntropyPRNG:
    """The source of the library's secret random values.

    Nobody who has not seen its values can guess them, and two calls never
    return the same thing. In deterministic mode
    (see `seed`) they are instead computed from the seed given to `seed`.

    Each thread reads from a generator of its own, kept in C. A generator
    starts from 32 bytes of the hardware (RDRAND, or the operating system's
    generator) and expands them. After each read it replaces its key, so the
    bytes it has already given cannot be computed from what it holds. It
    takes 32 more bytes from the hardware after every ``2^30`` bytes read. A
    forked process starts new generators instead of repeating its parent's.
    """

    def bytes(self, amount: int) -> bytes:
        """Return ``amount`` random bytes.

        This is the method to use by default. A request under 512 bytes is
        served from a 1 KiB pool that the calling thread refills from its
        generator; a larger one is read from the generator directly.

        Raises ``ValueError`` when ``amount`` is negative.
        """
        if amount < 0:
            raise ValueError(f"amount must be non-negative, got {amount}")
        if amount == 0:
            return b""
        out = ffi.new("uint8_t[]", amount)
        lib.generate_random_bytes(amount, out)
        return bytes(out)

    def below(self, bound: int) -> int:
        """Return a random integer, uniform in ``0, 1, ..., bound - 1``.

        The integer is exactly uniform. It is drawn by rejection: enough
        random bits for ``bound - 1`` are read, and read again while their
        value is not below ``bound``.

        Raises ``ValueError`` when ``bound`` is below 1.
        """
        if bound < 1:
            raise ValueError(f"bound must be at least 1, got {bound}")
        if bound == 1:
            return 0
        width = (bound - 1).bit_length()
        nbytes = (width + 7) // 8
        mask = (1 << width) - 1
        while True:
            value = int.from_bytes(self.bytes(nbytes), "little") & mask
            if value < bound:
                return value

    def below_many(self, count: int, bound: int) -> list[int]:
        """Return ``count`` random integers, each uniform in
        ``0, 1, ..., bound - 1`` and independent of the others.

        Each integer is exactly uniform, drawn by rejection in C as in
        `below`. What is rejected shows how many draws were discarded and
        nothing about the integers returned.

        Raises ``ValueError`` when ``count`` is negative or ``bound`` is not
        from 1 to ``2^64 - 1``.
        """
        if not 1 <= bound < 1 << 64:
            raise ValueError(f"bound must be in [1, 2**64), got {bound}")
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count == 0:
            return []
        out = ffi.new("uint64_t[]", count)
        lib.generate_uniform_below(out, count, bound)
        return [out[i] for i in range(count)]

    def normal(self, sigma: float) -> float:
        """Return a sample of the Gaussian (normal) distribution of mean 0
        and standard deviation ``sigma``, as a float.

        The sample is computed from 16 random bytes by the Box-Muller
        transform. It can be arbitrarily large: a caller that needs a bound
        must clamp it or draw again.
        """
        return lib.generate_normal_random(sigma)

    def seed_words(self) -> list[int]:
        """Return 32 random bytes as `SEED_WORDS` integers of 64 bits each.

        They come straight from the hardware. In deterministic mode they
        come from the calling thread's generator, like every other value.

        This is the raw material a generator starts from. To get random
        data, call `bytes`.
        """
        out = ffi.new("uint64_t[]", SEED_WORDS)
        lib.generate_rnd_seed(out)
        return [out[i] for i in range(SEED_WORDS)]

    def bytes_from_fresh_seed(self, amount: int) -> bytes:
        """Return ``amount`` random bytes read from the calling thread's
        generator directly, without going through its pool.

        `bytes` does the same for 512 bytes or more.

        Raises ``ValueError`` when ``amount`` is below 1.
        """
        if amount < 1:
            raise ValueError(f"amount must be at least 1, got {amount}")
        out = ffi.new("uint8_t[]", amount)
        lib.get_rnd_from_hash(amount, out)
        return bytes(out)

    def bytes_from_pool(self, amount: int) -> bytes:
        """Return ``amount`` random bytes from the calling thread's pool.

        The pool holds 1 KiB read ahead from the thread's generator, and is
        refilled when what remains does not cover a request. A request
        larger than the pool is read from the generator directly. `bytes`
        does the same for fewer than 512 bytes.

        Raises ``ValueError`` when ``amount`` is below 1.
        """
        if amount < 1:
            raise ValueError(f"amount must be at least 1, got {amount}")
        out = ffi.new("uint8_t[]", amount)
        lib.get_rnd_from_buffer(amount, out)
        return bytes(out)

    def seed(self, seed: bytes | int) -> None:
        """Put the library in deterministic mode: compute every random value
        from ``seed``.

        After the call nothing comes from the hardware. Every value drawn
        from this object, and so every key, noise sample and mask that the
        library generates, is computed from ``seed``, and is the same on
        every engine and platform. The mode lasts until `clear_seed`.

        What repeats from one run to the next depends on threads, because
        each thread has its own generator. The first thread that draws after
        the call gets generator 0, the next thread that draws gets generator
        1, and so on; a generator's values depend only on the seed and on
        its number. So:

        - a program that draws on one thread gets the same values on every
          run;
        - a program whose threads first draw in a fixed order does too;
        - when several threads draw at the same time, which thread gets
          which generator is decided by the scheduler, and the values a
          given thread gets can change between runs.

        The library's own parallel loops draw on the calling thread only, so
        they do not make a run less reproducible.

        Call this while no other thread is drawing. Whoever knows the seed
        can compute everything drawn in the mode, so the seed is as secret
        as the most secret of those values. `seeded` is not affected: each
        of its calls takes its own seed.

        :param seed: the seed, as bytes of any length. An integer from 0 to
            ``2^64 - 1`` is also accepted and stands for its eight bytes,
            lowest first.
        """
        if isinstance(seed, int):
            seed = seed.to_bytes(8, "little")
        lib.vfhe_prng_seed(seed, len(seed))

    def clear_seed(self) -> None:
        """Leave deterministic mode: draw from the hardware again.

        The seed given to `seed` is forgotten, and each thread starts a new
        generator from the hardware the next time it draws. Call this while
        no other thread is drawing. It does nothing when the library is not
        in deterministic mode, apart from starting new generators.
        """
        lib.vfhe_prng_clear_deterministic_seed()

    @contextmanager
    def deterministic(self, seed: bytes | int) -> Iterator[None]:
        """Run a ``with`` block in deterministic mode.

        Calls `seed` with ``seed`` on entry and `clear_seed` on exit, also
        when the block raises. `seed` says what is reproducible. For
        example, these two blocks draw the same bytes::

            with entropy.deterministic(b"test 7"):
                first = entropy.bytes(16)
            with entropy.deterministic(b"test 7"):
                again = entropy.bytes(16)
        """
        self.seed(seed)
        try:
            yield
        finally:
            self.clear_seed()


class SeededPRNG:
    """The source of values that are computed from a seed the caller passes.

    Every method takes a ``seed`` and a ``context``, and returns the same
    values for the same arguments on every run, engine and platform. A
    protocol uses it for values that two parties must both compute, such as
    a verifier's challenges. Deterministic mode (`EntropyPRNG.seed`) does
    not change what it returns.

    ``context`` separates uses: the same seed under two different contexts
    gives two unrelated sequences. Pass a fixed byte string for each place
    that draws, never one a caller controls.
    """

    def below(self, bound: int, context: bytes, seed: bytes) -> int:
        """Return the first integer of the sequence that ``context`` and
        ``seed`` define below ``bound``: ``below_many(1, bound, context,
        seed)[0]``. It is uniform in ``0, 1, ..., bound - 1``."""
        return self.below_many(1, bound, context, seed)[0]

    def below_many(
        self, count: int, bound: int, context: bytes, seed: bytes, start: int = 0
    ) -> list[int]:
        """Return ``count`` integers of the sequence that ``context`` and
        ``seed`` define below ``bound``, from position ``start`` on.

        The sequence is infinite, and each of its integers is uniform in
        ``0, 1, ..., bound - 1`` and independent of the others. Integer
        ``i`` depends only on ``i``, ``bound``, ``context`` and ``seed``. So
        a larger ``count`` extends the list without changing its beginning,
        and a part of the sequence costs only its own integers:
        ``below_many(k, ..., start=j)`` equals ``below_many(j + k, ...)[j:]``
        without computing the first ``j``.

        Raises ``ValueError`` when ``bound`` is not from 1 to ``2^64 - 1``,
        when ``count`` or ``start`` is negative, or when ``context`` holds a
        zero byte. C reads ``context`` as a string that ends at its first
        zero byte, so one inside it would cut the context short.
        """
        if not 1 <= bound < 1 << 64:
            raise ValueError(f"bound must be in [1, 2**64), got {bound}")
        if b"\0" in context:
            raise ValueError("context must not contain a NUL byte")
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if start < 0:
            raise ValueError(f"start must be non-negative, got {start}")
        if count == 0:
            return []
        out = ffi.new("uint64_t[]", count)
        lib.prng_sample_below_from(out, count, start, bound, context, seed, len(seed))
        return [out[i] for i in range(count)]

    def bytes(self, amount: int, context: bytes, seed: bytes) -> bytes:
        """Return ``amount`` bytes computed from ``context`` and ``seed``.

        They are the first ``amount`` integers below 256 of `below_many`,
        each uniform and independent of the others.

        Raises ``ValueError`` when ``amount`` is negative.
        """
        if amount < 0:
            raise ValueError(f"amount must be non-negative, got {amount}")
        if amount == 0:
            return b""
        return bytes(self.below_many(amount, 256, context, seed))


entropy = EntropyPRNG()
seeded = SeededPRNG()
