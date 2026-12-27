# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The secret keys, `MLWEKeyCodec` and `LWEKeyCodec`: small signed coefficients at the narrowest width."""

from __future__ import annotations

import array
from typing import TYPE_CHECKING

from _vfhe_proto.vfhe.mlwe.io.v1 import io_pb2 as pb
from vfhe.arith.codec import RingCodec
from vfhe.mlwe.lwe import LWE_Key
from vfhe.mlwe.mlwe import (
    MLWE_Key,
)
from vfhe.stats import (
    CenteredBinomial,
    DiscreteGaussian,
    Distribution,
    RoundedGaussian,
)
from vfhe.util.io import Codec
from vfhe.util.io.protobuf import MessageBytesCodec, ObjectMessageCodec

from .scheme import MLWESchemeCodec, SchemeCodec

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import IO


def _distribution_message(distribution: Distribution) -> pb.Distribution:
    if isinstance(distribution, RoundedGaussian):
        return pb.Distribution(rounded_gaussian=distribution.sigma)
    if isinstance(distribution, DiscreteGaussian):
        return pb.Distribution(discrete_gaussian=distribution.sigma)
    if isinstance(distribution, CenteredBinomial):
        return pb.Distribution(centered_binomial=distribution.eta)
    raise ValueError(f"no encoding for the error distribution {distribution!r}")


def _distribution(message: pb.Distribution) -> Distribution:
    law = message.WhichOneof("law")
    if law == "rounded_gaussian":
        return RoundedGaussian(message.rounded_gaussian)
    if law == "discrete_gaussian":
        return DiscreteGaussian(message.discrete_gaussian)
    if law == "centered_binomial":
        return CenteredBinomial(message.centered_binomial)
    raise ValueError("a key without an error distribution: corrupt stream")


def _signed_code(width: int) -> str:
    """The `array` type code of a signed integer of ``width`` bytes."""
    return next(c for c in "bhilq" if array.array(c).itemsize == width)


def _pack_signed(values: Sequence[int]) -> tuple[int, bytes]:
    """The smallest width in 1, 2, 4, 8 bytes holding every value, and the
    values packed at that width."""
    lo, hi = min(values), max(values)
    for width in (1, 2, 4, 8):
        if -(1 << (8 * width - 1)) <= lo and hi < (1 << (8 * width - 1)):
            return width, array.array(_signed_code(width), values).tobytes()
    raise ValueError("a secret key coefficient does not fit in 64 bits")


def _unpack_signed(width: int, data: bytes, count: int) -> list[int]:
    if len(data) != width * count:
        raise ValueError(f"{len(data)} bytes of key coefficients: corrupt stream")
    return array.array(_signed_code(width), data).tolist()


class MLWEKeyCodec(Codec[MLWE_Key]):
    """A secret key: its scheme through ``schemes``, then its small signed coefficients."""

    body = MessageBytesCodec(pb.Key)

    def __init__(self, schemes: SchemeCodec | None = None) -> None:
        self.schemes = schemes or MLWESchemeCodec()

    def encode(self, obj: MLWE_Key, stream: IO[bytes], /) -> None:
        self.schemes.encode(obj.scheme, stream)
        width, packed = _pack_signed([x for comp in obj.key for x in comp])
        self.body.encode(
            pb.Key(
                ring=self.schemes.rings.to_message(obj.ring),
                error=_distribution_message(obj.error_distribution),
                width=width,
                lengths=[len(comp) for comp in obj.key],
                coefficients=packed,
            ),
            stream,
        )

    def decode(self, stream: IO[bytes], /) -> MLWE_Key:
        scheme = self.schemes.decode(stream)
        message = self.body.decode(stream)
        flat = _unpack_signed(message.width, message.coefficients, sum(message.lengths))
        key, at = [], 0
        for n in message.lengths:
            key.append(flat[at : at + n])
            at += n
        ring = self.schemes.rings.from_message(message.ring)
        return MLWE_Key(key, _distribution(message.error), scheme, ring=ring)


class LWEKeyCodec(ObjectMessageCodec[LWE_Key, pb.LWEKey]):
    """An LWE secret key, as `MLWEKeyCodec` writes one; its ring through ``rings``."""

    message = pb.LWEKey

    def __init__(self, rings: RingCodec | None = None) -> None:
        self.rings = rings or RingCodec()

    def to_message(self, obj: LWE_Key, /) -> pb.LWEKey:
        width, packed = _pack_signed(obj.get_s())
        message = pb.LWEKey(
            ring=self.rings.to_message(obj.ring),
            n=obj.n,
            width=width,
            coefficients=packed,
        )
        if obj.error_distribution is not None:
            message.error.CopyFrom(_distribution_message(obj.error_distribution))
        return message

    def from_message(self, message: pb.LWEKey, /) -> LWE_Key:
        s = _unpack_signed(message.width, message.coefficients, message.n)
        error = _distribution(message.error) if message.HasField("error") else None
        return LWE_Key(
            self.rings.from_message(message.ring),
            key=s,
            n=message.n,
            error_distribution=error,
        )
