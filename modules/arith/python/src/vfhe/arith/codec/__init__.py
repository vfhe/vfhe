# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""`vfhe.util.io` codecs for RNS rings and polynomials, `RingCodec` and `PolynomialCodec` with their row encoding, and for fields, `FieldCodec` with the bytes of field elements and vectors.

A ring is written by its primes, since base indices depend on the order a
process built its rings in; rows go in ascending prime value. A ring also
records each prime's NTT root, because NTT-domain rows (seeded ones included)
only mean the same to a reader with the same roots: `RingCodec.require_same_transform`
checks that before rows are read.
"""

from .field import FieldCodec
from .polynomial import PolynomialCodec
from .ring import RingCodec

__all__ = ["FieldCodec", "PolynomialCodec", "RingCodec"]
