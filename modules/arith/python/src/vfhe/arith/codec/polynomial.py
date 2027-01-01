# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""`PolynomialCodec`: a polynomial as its ring, then its rows."""

from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING

from _vfhe_proto.vfhe.arith.io.v1 import io_pb2 as pb
from vfhe.arith.impl.rns.polynomial import RNSPolynomial
from vfhe.arith.impl.rns.polynomial import repr as Repr
from vfhe.util.io import Codec
from vfhe.util.io.protobuf import MessageBytesCodec

from .ring import RingCodec
from .rows import (
    DOMAINS,
    RowReader,
    RowWriter,
    held_domain,
    rows_options,
    target_domain,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import IO, Any


class PolynomialCodec(Codec[RNSPolynomial]):
    """An `RNSPolynomial` as its ring, through ``rings``, then its rows; ``packing`` and ``domain`` as `rows_options` says."""

    body = MessageBytesCodec(pb.Polynomial)

    def __init__(
        self,
        rings: RingCodec | None = None,
        packing: str = "word",
        domain: str = "held",
    ) -> None:
        self.rings = rings or RingCodec()
        self.packing, self.domain = rows_options(packing, domain)

    def encode(self, obj: RNSPolynomial, stream: IO[bytes], /) -> None:
        if obj.repr not in DOMAINS:
            raise ValueError("cannot write a polynomial that holds no value")
        self.rings.encode(obj.ring, stream)
        domain = target_domain(obj.repr, self.domain)
        view = obj._viewed_as(domain)  # noqa: SLF001 - a copy only if it converts
        self.body.encode(
            pb.Polynomial(
                domain=DOMAINS[domain],
                packing=self.packing,
                rows=RowWriter(obj.ring, self.packing).rows(view.obj),
            ),
            stream,
        )

    def decode(self, stream: IO[bytes], /) -> RNSPolynomial:
        out, message = self._decode_unfilled(stream)
        RowReader(out.ring, message.packing).read(message.rows, out.obj)
        return out

    def decode_batch(self, stream: IO[bytes], count: int, /) -> list[RNSPolynomial]:
        """Returns the next ``count`` polynomials of ``stream``, the same that `decode` gives one at a time.

        They are filled on the library's threads. On a machine with several
        NUMA nodes this also spreads them over the nodes, where `decode`
        leaves them on the node of the calling thread.
        """
        out: list[RNSPolynomial] = []

        def unfilled(
            run: Iterator[tuple[RNSPolynomial, pb.Polynomial]],
        ) -> Iterator[tuple[bytes, Any]]:
            for p, message in run:
                out.append(p)
                yield message.rows, p.obj

        records = (self._decode_unfilled(stream) for _ in range(count))
        for (ring, packing), run in groupby(
            records, key=lambda record: (record[0].ring, record[1].packing)
        ):
            RowReader(ring, packing).read_batch(unfilled(run))
        return out

    def _decode_unfilled(
        self, stream: IO[bytes]
    ) -> tuple[RNSPolynomial, pb.Polynomial]:
        """The next polynomial, its rows not filled yet, and the message that holds them."""
        ring = self.rings.decode(stream)
        message = self.body.decode(stream)
        domain = held_domain(message.domain)
        if domain == Repr.ntt:
            self.rings.require_same_transform(ring)
        return RNSPolynomial(ring, domain), message
