# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Probability distributions over the integers, each with its sampler.

A distribution is a small immutable object. It gives its parameters, its
variance, the bound of its support and the probability of each value.
`Distribution.sample` draws from it. The randomness comes from `vfhe.crypto`:
from the entropy stream when no seed is given, and from the byte stream of
the seed otherwise.

A distribution that its variance determines can be built from the variance.
For example, ``CenteredBinomial(var=10.5)`` is ``CenteredBinomial(21)``, and
``DiscreteGaussian(var=10.24)`` is ``DiscreteGaussian(3.2)``.

The same distribution and seed give the same integers on every engine and
platform. The caller decides whether a seed may be public. A sampler runs in
time independent of the seed only where its class says so.
"""

from __future__ import annotations

import dataclasses
import decimal
import functools
import math
from abc import ABC, abstractmethod
from fractions import Fraction
from typing import Any

from vfhe.crypto import entropy, seeded
from vfhe.util.bindings import ffi, lib


class Distribution(ABC):
    """A probability distribution over the integers, symmetric around 0."""

    @property
    @abstractmethod
    def variance(self) -> Fraction | float:
        """Return the variance of one sample."""

    @property
    def standard_deviation(self) -> float:
        """Return the square root of `variance`."""
        return math.sqrt(self.variance)

    @property
    @abstractmethod
    def bound(self) -> int | None:
        """Return the largest absolute value a sample can take, or None when
        there is no largest one."""

    @abstractmethod
    def pmf(self, value: int) -> Fraction | float:
        """Return the probability that a sample equals ``value``."""

    @abstractmethod
    def probabilities(self) -> dict[int, Fraction | float]:
        """Return a dictionary from each possible value to its probability.

        When `bound` is None, the dictionary holds only the values up to ten
        standard deviations from 0. The values left out have a total
        probability below ``2^-70``.
        """

    @abstractmethod
    def sample(self, count: int, seed: bytes | None = None) -> list[int]:
        """Draw ``count`` independent samples and return them as a list.

        Without a seed the samples are fresh, from the entropy stream. With
        one they are the first ``count`` of the sequence that ``seed``
        defines. Raises ``ValueError`` when ``count`` is negative, or when a
        seed is given to a distribution that takes none.
        """

    def as_native(self) -> Any:
        """Return the distribution in the form the native (C) samplers read.

        The result is a cffi pointer to an ``IntegerDistribution``, the C
        structure of ``stats.h``. It keeps the memory it points to alive.
        Raises ``ValueError`` when the distribution has no native sampler.
        """
        raise ValueError(f"{self!r} has no native sampler")


def _check_count(count: int) -> None:
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")


def _one_of(name: str, value: float | None, var: float | Fraction | None) -> None:
    if (value is None) == (var is None):
        raise ValueError(f"give {name} or var, one of the two")


def _native(kind: str, sigma: float = 0.0, eta: int = 0, table: Any = None) -> Any:
    """Build the ``IntegerDistribution`` of the given kind and parameters."""
    native = ffi.new("IntegerDistribution *")
    native.kind = getattr(lib, "INTEGER_DISTRIBUTION_" + kind)
    native.sigma = sigma
    native.eta = eta
    if table is not None:
        native.table = table
        native.table_length = len(table) // 2
    # The unused default argument keeps the table alive as long as `native`.
    return ffi.gc(native, lambda _pointer, _keep=table: None)


@dataclasses.dataclass(frozen=True, init=False)
class CenteredBinomial(Distribution):
    """The centered binomial distribution of parameter ``eta``.

    A sample is the sum of ``eta`` uniform bits minus the sum of ``eta``
    other uniform bits. It lies in ``[-eta, eta]`` and has variance
    ``eta / 2``. It equals ``k`` with probability
    ``C(2 eta, eta + k) / 4^eta``, where ``C`` is the binomial coefficient.
    For ``eta = 2``, the values -2, -1, 0, 1, 2 have probabilities 1/16, 1/4,
    3/8, 1/4, 1/16.

    Give either ``eta``, an integer from 1 to 32, or the variance ``var``.
    For example, ``CenteredBinomial(var=10.5)`` is ``CenteredBinomial(21)``.
    Raises ``ValueError`` when no such ``eta`` exists, or when not exactly
    one of the two is given.

    The sampler is native and reads ``2 eta`` bits per sample. It runs in
    time independent of the bytes and of the samples, with or without a
    seed. For ``eta`` 2 and 3 it computes ``SamplePolyCBD`` of ML-KEM
    [FIPS 203] on the same bytes.

    [FIPS 203] NIST. Module-Lattice-Based Key-Encapsulation Mechanism
    Standard. 2024.
    """

    eta: int

    def __init__(self, eta: int | None = None, *, var: float | Fraction | None = None):
        _one_of("eta", eta, var)
        if var is not None:
            doubled = Fraction(var) * 2  # exact for a float
            if doubled.denominator != 1:
                raise ValueError(
                    f"no centered binomial has variance {var}: it is eta / 2"
                )
            eta = int(doubled)
        if eta is None or not 1 <= eta <= 32:
            raise ValueError(f"eta must be from 1 to 32, got {eta}")
        object.__setattr__(self, "eta", eta)

    @property
    def variance(self) -> Fraction:
        return Fraction(self.eta, 2)

    @property
    def bound(self) -> int:
        return self.eta

    def pmf(self, value: int) -> Fraction:
        if abs(value) > self.eta:
            return Fraction(0)
        return Fraction(math.comb(2 * self.eta, self.eta + value), 4**self.eta)

    def probabilities(self) -> dict[int, Fraction | float]:
        return {k: self.pmf(k) for k in range(-self.eta, self.eta + 1)}

    def byte_count(self, count: int) -> int:
        """Return how many bytes `from_bytes` reads for ``count`` samples."""
        _check_count(count)
        return (2 * self.eta * count + 7) // 8

    def from_bytes(self, count: int, data: bytes) -> list[int]:
        """Compute ``count`` samples from the bits of ``data``.

        The bits of each byte are read from the lowest to the highest. Each
        sample takes the next ``2 eta`` bits. It is the sum of the first
        ``eta`` of them minus the sum of the last ``eta``.

        For example, with ``eta = 2`` the byte ``0b01111011`` gives the
        samples ``[1, 1]``. The first reads the bits 1, 1, 0, 1, and the
        second reads the bits 1, 1, 1, 0.

        Raises ``ValueError`` when ``data`` is shorter than
        ``byte_count(count)`` bytes. Any further bytes are ignored.
        """
        if len(data) < self.byte_count(count):
            raise ValueError(
                f"{count} samples read {self.byte_count(count)} bytes, got {len(data)}"
            )
        out = ffi.new("int64_t[]", count)
        lib.centered_binomial_from_bytes(out, count, self.eta, data)
        return list(out)

    def sample(self, count: int, seed: bytes | None = None) -> list[int]:
        _check_count(count)
        out = ffi.new("int64_t[]", count)
        if seed is None:
            lib.centered_binomial_from_entropy(out, count, self.eta)
        else:
            lib.centered_binomial_from_seed(out, count, 0, self.eta, seed, len(seed))
        return list(out)

    def as_native(self) -> Any:
        return _native("CENTERED_BINOMIAL", eta=self.eta)


# The number of bits of the uniform integer that is compared with the table's
# entries to draw one sample.
_TABLE_BITS = 127


@functools.lru_cache(maxsize=64)
def _cumulative_table(sigma: float) -> tuple[int, ...]:
    """Compute the table the discrete Gaussian sampler of ``sigma`` reads.

    Entry ``i`` is ``floor(2^127 Pr[|k| > i])``, where ``k`` is a sample. The
    table stops before the first entry that would be 0. For ``sigma = 1``,
    the first entries divided by ``2^127`` are about 0.6011, 0.1171, 0.0091.

    The computation uses 60-digit decimal arithmetic, so the integers are the
    same on every platform.
    """
    with decimal.localcontext() as context:
        context.prec = 60
        two_sigma_squared = 2 * decimal.Decimal(sigma) ** 2
        # The values beyond `reach` have a total probability below 2^-130.
        reach = math.ceil(13.5 * sigma) + 2
        weights = [
            (-decimal.Decimal(k * k) / two_sigma_squared).exp()
            for k in range(reach + 1)
        ]
        total = weights[0] + 2 * sum(weights[1:])
        table, above = [], 2 * sum(weights[1:])
        for k in range(1, reach + 1):
            scaled = int(
                (above / total * (1 << _TABLE_BITS)).to_integral_value(
                    decimal.ROUND_FLOOR
                )
            )
            if scaled <= 0:
                break
            table.append(scaled)
            above -= 2 * weights[k]
    return tuple(table)


@dataclasses.dataclass(frozen=True, init=False)
class DiscreteGaussian(Distribution):
    """The discrete Gaussian distribution of parameter ``sigma``.

    It gives each integer ``k`` a probability proportional to
    ``exp(-k^2 / (2 sigma^2))``.

    Give either ``sigma`` or the variance ``var``.
    ``DiscreteGaussian(var=v)`` is ``DiscreteGaussian(sqrt(v))``, so ``var``
    is met approximately: the variance differs from ``sigma^2`` by less than
    ``2^-47`` when ``sigma`` is at least 1.4, and can differ by more for a
    smaller one. Raises ``ValueError`` when ``sigma`` is not positive, or when
    not exactly one of the two is given.

    The sampler is native. It reads a table of the probabilities
    ``Pr[|k| > i]``, rounded down to 127 bits. The table is computed from
    ``sigma`` in decimal arithmetic, so it is the same on every platform.
    `pmf`, `variance` and `bound` describe the table, so they are exact for
    the samples. Each ``Pr[|k| > i]`` is within ``2^-127`` of its value for
    the ideal distribution. The absolute value of a sample is at most about
    ``13.3 sigma``.

    A sample reads 16 random bytes and every entry of the table. The time is
    independent of the bytes and of the samples, with or without a seed. It
    grows with ``sigma``. The sampler is meant for ``sigma`` up to a few
    tens.
    """

    sigma: float

    def __init__(
        self, sigma: float | None = None, *, var: float | Fraction | None = None
    ):
        _one_of("sigma", sigma, var)
        if var is not None:
            sigma = math.sqrt(var)
        if sigma is None or not sigma > 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        object.__setattr__(self, "sigma", float(sigma))

    @property
    def _table(self) -> tuple[int, ...]:
        return _cumulative_table(self.sigma)

    @property
    def variance(self) -> Fraction:
        return sum(
            (k * k * self.pmf(k) for k in range(-self.bound, self.bound + 1)),
            Fraction(0),
        )

    @property
    def bound(self) -> int:
        return len(self._table)

    def pmf(self, value: int) -> Fraction:
        table, magnitude = self._table, abs(value)
        if magnitude > len(table):
            return Fraction(0)
        above = table[magnitude] if magnitude < len(table) else 0
        below = table[magnitude - 1] if magnitude else 1 << _TABLE_BITS
        # `below - above` is the probability of the magnitude, times 2^127. A
        # non-zero magnitude splits it evenly between its two signs.
        return Fraction(below - above, (2 if magnitude else 1) << _TABLE_BITS)

    def probabilities(self) -> dict[int, Fraction | float]:
        return {k: self.pmf(k) for k in range(-self.bound, self.bound + 1)}

    def _native_table(self) -> Any:
        """Copy the table to C memory, each entry as its high 64-bit word
        and then its low one."""
        words = ffi.new("uint64_t[]", 2 * len(self._table))
        for i, entry in enumerate(self._table):
            words[2 * i], words[2 * i + 1] = entry >> 64, entry & ((1 << 64) - 1)
        return words

    def sample(self, count: int, seed: bytes | None = None) -> list[int]:
        _check_count(count)
        out, table = ffi.new("int64_t[]", count), self._native_table()
        if seed is None:
            lib.discrete_gaussian_from_entropy(out, count, table, len(self._table))
        else:
            lib.discrete_gaussian_from_seed(
                out, count, 0, table, len(self._table), seed, len(seed)
            )
        return list(out)

    def as_native(self) -> Any:
        return _native(
            "DISCRETE_GAUSSIAN", sigma=self.sigma, table=self._native_table()
        )


_TERNARY_CONTEXT = b"vfhe 2026-12-26 uniform ternary from a public seed"


@dataclasses.dataclass(frozen=True)
class UniformTernary(Distribution):
    """The uniform distribution on ``{-1, 0, 1}``.

    A sample is a uniform integer in ``{0, 1, 2}``, minus one. The integer is
    drawn by rejection: a value out of range is discarded and drawn again. The
    time therefore depends on the values discarded, and not on the ones kept.

    Seeded samples come from `vfhe.crypto.seeded`, the sampler of public
    values.
    """

    @property
    def variance(self) -> Fraction:
        return Fraction(2, 3)

    @property
    def bound(self) -> int:
        return 1

    def pmf(self, value: int) -> Fraction:
        return Fraction(1, 3) if abs(value) <= 1 else Fraction(0)

    def probabilities(self) -> dict[int, Fraction | float]:
        return {k: Fraction(1, 3) for k in (-1, 0, 1)}

    def sample(self, count: int, seed: bytes | None = None) -> list[int]:
        _check_count(count)
        if seed is None:
            values = entropy.below_many(count, 3)
        else:
            values = seeded.below_many(count, 3, _TERNARY_CONTEXT, seed)
        return [v - 1 for v in values]


@dataclasses.dataclass(frozen=True, init=False)
class RoundedGaussian(Distribution):
    """The rounded Gaussian distribution of parameter ``sigma`` [HLS18].

    A sample is a real Gaussian of mean 0 and standard deviation ``sigma``,
    rounded to the nearest integer. It equals ``k`` with the probability that
    the real Gaussian falls in ``[k - 1/2, k + 1/2)``.

    `variance` returns ``sigma^2 + 1/12``, which is an approximation. Its
    error is below ``2^-50`` when ``sigma`` is at least 1.4, and about
    ``10^-5`` at ``sigma = 0.8``.

    Give either ``sigma`` or the variance ``var``.
    ``RoundedGaussian(var=v)`` is ``RoundedGaussian(sqrt(v - 1/12))``. Raises
    ``ValueError`` when ``sigma`` is not positive, when ``var`` is not above
    1/12, or when not exactly one of the two is given.

    The sampler is the Box-Muller transform in double precision. Its time
    depends on the sample. Its samples can differ between platforms, so
    `sample` takes no seed and raises ``ValueError`` when given one.

    [HLS18] Hulsing, Lange, Smeets. Rounded Gaussians: Fast and Secure
    Constant-Time Sampling for Lattice-Based Crypto. PKC 2018.
    """

    sigma: float

    def __init__(
        self, sigma: float | None = None, *, var: float | Fraction | None = None
    ):
        _one_of("sigma", sigma, var)
        if var is not None:
            if not var > 1 / 12:
                raise ValueError(
                    f"a rounded Gaussian's variance is above 1/12, got {var}"
                )
            sigma = math.sqrt(var - 1 / 12)
        if sigma is None or not sigma > 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        object.__setattr__(self, "sigma", float(sigma))

    @property
    def variance(self) -> float:
        return self.sigma**2 + 1 / 12

    @property
    def bound(self) -> None:
        return None

    def pmf(self, value: int) -> float:
        scale = self.sigma * math.sqrt(2)
        # erfc is small in the tail, so the difference of two of its values
        # keeps its relative precision there. With erf both would be near 1.
        low, high = abs(value) - 0.5, abs(value) + 0.5
        return 0.5 * (math.erfc(low / scale) - math.erfc(high / scale))

    def probabilities(self) -> dict[int, Fraction | float]:
        reach = math.ceil(10 * self.sigma) + 1
        return {k: self.pmf(k) for k in range(-reach, reach + 1)}

    def sample(self, count: int, seed: bytes | None = None) -> list[int]:
        _check_count(count)
        if seed is not None:
            raise ValueError("the rounded Gaussian has no seeded sampler")
        return [math.floor(entropy.normal(self.sigma) + 0.5) for _ in range(count)]

    def as_native(self) -> Any:
        return _native("ROUNDED_GAUSSIAN", sigma=self.sigma)
