# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""RNS rings and polynomials through vfhe.util.io, and polynomials from a seed."""

import io
import json
import os
import subprocess
import sys
import textwrap

import pytest
from _vfhe_proto.vfhe.arith.io.v1 import io_pb2 as pb
from google.protobuf import proto
from vfhe.arith import Polynomial, Ring
from vfhe.arith import repr as Repr
from vfhe.arith.codec import PolynomialCodec, RingCodec
from vfhe.arith.codec.rows import RowReader, RowWriter
from vfhe.util.bindings import ffi, lib

# A prime below 2^14 (stored 16-bit), narrow (stored 32-bit), a prime between 2^30 and 2^32 (stored 64-bit,
# written as 4-byte words), and wide primes up to the 62-bit limit.
PRIME_SIZES = [[28, 50], [31, 32, 40], [60, 61, 49], [14, 28, 50]]


def _ring(N, sizes, split):
    return Ring(N, prime_size=sizes, split_degree=split)


def _values(ring, seed=1):
    return [((i * 7919 + seed) * 104729) % 2**40 - 2**39 for i in range(ring.N)]


@pytest.mark.parametrize("sizes", PRIME_SIZES)
@pytest.mark.parametrize("split", [1, 4])
@pytest.mark.parametrize("packing", ["word", "tight"])
@pytest.mark.parametrize("domain", ["held", "mul", "canonical"])
@pytest.mark.parametrize("held", [Repr.coeff, Repr.ntt])
def test_polynomial_round_trip(sizes, split, packing, domain, held):
    ring = _ring(256, sizes, split)
    p = Polynomial(ring).from_bigint_array(_values(ring))
    p.to_repr(held)
    codec = PolynomialCodec(RingCodec(ring), packing, domain)
    back = codec.decode(io.BytesIO(dumps(codec, p)))
    assert back.ring is ring
    expected = {"held": held, "mul": Repr.ntt, "canonical": Repr.coeff}[domain]
    assert back.repr == expected
    assert back == p
    assert p.repr == held  # writing never converts the object written


def test_tight_packing_is_smaller_by_the_bit_count():
    ring = _ring(1024, [28, 50], 1)
    p = Polynomial(ring).from_bigint_array(_values(ring))
    word = len(_messages(dumps(PolynomialCodec(packing="word"), p))[1].rows)
    tight = len(_messages(dumps(PolynomialCodec(packing="tight"), p))[1].rows)
    assert word - tight == 1024 * (4 + 8) - 1024 * (28 + 50) // 8


def test_ring_rebuilt_from_its_primes():
    ring = _ring(128, [40, 45, 50], 2)
    p = Polynomial(ring).from_bigint_array(_values(ring))
    back = PolynomialCodec().decode(io.BytesIO(dumps(PolynomialCodec(), p)))
    assert back.ring is not ring
    assert back.ring.primes == ring.primes  # the ring's own order, kept
    assert back.ring.mask == ring.mask
    assert back == p


def dumps(codec, obj) -> bytes:
    buf = io.BytesIO()
    codec.encode(obj, buf)
    return buf.getvalue()


def _messages(data: bytes) -> tuple[pb.Ring, pb.Polynomial]:
    """A polynomial's stream: its ring, then its rows."""
    f = io.BytesIO(data)
    return proto.parse_length_prefixed(pb.Ring, f), proto.parse_length_prefixed(
        pb.Polynomial, f
    )


def _dumps_messages(*messages) -> bytes:
    f = io.BytesIO()
    for message in messages:
        proto.serialize_length_prefixed(message, f)
    return f.getvalue()


def test_a_residue_above_its_prime_is_refused():
    ring = _ring(64, [50], 1)
    p = Polynomial(ring).from_bigint_array(_values(ring))
    for packing in ["word", "tight"]:
        ring_message, poly = _messages(dumps(PolynomialCodec(packing=packing), p))
        poly.rows = b"\xff" * 7 + poly.rows[7:]  # >= 2^50 in the first residue
        with pytest.raises(ValueError, match="not below"):
            PolynomialCodec().decode(io.BytesIO(_dumps_messages(ring_message, poly)))


@pytest.mark.parametrize("field", ["packing", "domain"])
def test_an_unknown_packing_or_domain_is_refused(field):
    ring = _ring(64, [50], 1)
    p = Polynomial(ring).from_bigint_array(_values(ring))
    ring_message, poly = _messages(dumps(PolynomialCodec(), p))
    setattr(poly, field, 7)  # a value this vfhe lacks
    with pytest.raises(ValueError, match=f"unknown row {field}"):
        PolynomialCodec().decode(io.BytesIO(_dumps_messages(ring_message, poly)))


def test_ntt_rows_need_the_same_roots():
    ring = _ring(64, [50], 1)
    p = Polynomial(ring).from_bigint_array(_values(ring))
    p.to_NTT()
    ring_message, poly = _messages(dumps(PolynomialCodec(), p))
    ring_message.roots[0] -= 1
    with pytest.raises(ValueError, match="other roots of unity"):
        PolynomialCodec().decode(io.BytesIO(_dumps_messages(ring_message, poly)))
    # The coefficient domain does not depend on the roots.
    canonical = PolynomialCodec(domain="canonical")
    canonical.decode(io.BytesIO(dumps(canonical, p)))


def test_seeded_polynomial_is_its_rows_expansion():
    ring = _ring(256, [28, 50, 60], 4)
    a = Polynomial(ring)
    lib.polynomial_RNS_expand_seeded(a.obj, b"seed", 4, 3)
    a.repr = Repr.ntt
    again = Polynomial(ring)
    lib.polynomial_RNS_expand_seeded(again.obj, b"seed", 4, 3)
    again.repr = Repr.ntt
    assert a == again
    other = Polynomial(ring)
    lib.polynomial_RNS_expand_seeded(other.obj, b"seed", 4, 4)
    other.repr = Repr.ntt
    assert a != other
    rows = a.get_coeff_matrix(repr=Repr.ntt)
    for q, row in zip(ring.primes, rows, strict=True):
        assert all(0 <= v < q for v in row)
    for idx in ring.prime_indices:
        assert lib.polynomial_RNS_matches_seeded(a.obj, False, idx, b"seed", 4, 3)
        assert not lib.polynomial_RNS_matches_seeded(a.obj, False, idx, b"seed", 4, 2)
    a.to_coeff()
    for idx in ring.prime_indices:
        assert lib.polynomial_RNS_matches_seeded(a.obj, True, idx, b"seed", 4, 3)


def test_seeded_rows_are_named_by_prime():
    # The same prime in two rings, at different base positions: same row.
    big = _ring(256, [50, 51, 52], 1)
    small = Ring(256, primes=[big.primes[2]], prime_size=[52], split_degree=1)
    x, y = Polynomial(big), Polynomial(small)
    for p in (x, y):
        lib.polynomial_RNS_expand_seeded(p.obj, b"k", 1, 0)
        p.repr = Repr.ntt
    assert x.get_coeff_matrix(repr=Repr.ntt)[2] == y.get_coeff_matrix(repr=Repr.ntt)[0]


_CHILD = textwrap.dedent(
    """
    import json, sys
    from vfhe.arith import Polynomial, Ring
    from vfhe.arith import repr as Repr
    from vfhe.arith.codec import PolynomialCodec
    primes = json.loads(sys.argv[1])
    # Populate the base with the primes in reverse, and another prime first,
    # so every prime sits at another base index than in the writer.
    Ring(256, prime_size=[45], split_degree=1)
    for p in reversed(primes):
        Ring(256, primes=[p], prime_size=[p.bit_length()], split_degree=1)
    with open(sys.argv[2], "rb") as f:
        p = PolynomialCodec().decode(f)
    print(json.dumps({"ntt": p.repr == Repr.ntt,
                      "rows": p.get_coeff_matrix(repr=Repr.ntt),
                      "primes": p.ring.primes}))
    """
)


def test_another_process_with_another_base_order_reads_the_same(tmp_path):
    ring = _ring(256, [50, 40, 60], 1)
    ring.quotient_ring(ell=1)
    p = Polynomial(ring).from_bigint_array(_values(ring))
    p.to_NTT()
    path = tmp_path / "p.vfhe"
    with open(path, "wb") as f:
        PolynomialCodec().encode(p, f)
    # The child picks its own engine: under an emulator it runs on the bare CPU.
    env = {k: v for k, v in os.environ.items() if k != "VFHE_ENGINE"}
    out = subprocess.run(  # noqa: S603 - this interpreter, a fixed script
        [
            sys.executable,
            "-W",
            "ignore",
            "-c",
            _CHILD,
            json.dumps(ring.primes),
            str(path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    got = json.loads(out.stdout)
    assert got["ntt"]
    assert got["primes"] == ring.primes
    assert got["rows"] == p.get_coeff_matrix(repr=Repr.ntt)


def test_a_padding_bit_of_a_tight_row_is_refused():
    """At degree 16 a tight row of a 30-bit prime is 480 bits in 8 words of
    64: the last 32 bits are padding, which the writer leaves at zero. Rows
    with any one of them set are refused."""
    ring = _ring(16, [30], 1)
    p = Polynomial(ring).from_bigint_array(_values(ring))
    writer = RowWriter(ring, pb.PACKING_TIGHT)
    rows = writer.rows(p.obj)
    assert len(rows) == 64 and rows[60:] == bytes(4)
    out = Polynomial(ring)
    RowReader(ring, pb.PACKING_TIGHT).read(rows, out.obj)
    out.repr = p.repr
    assert out == p
    for bit in (480, 481, 511):
        bad = bytearray(rows)
        bad[bit // 8] |= 1 << (bit % 8)
        with pytest.raises(ValueError, match="padding bit"):
            RowReader(ring, pb.PACKING_TIGHT).read(bytes(bad), out.obj)


def test_expansion_matches_crypto_definition():
    ring = _ring(64, [50], 1)
    a = Polynomial(ring)
    lib.polynomial_RNS_expand_seeded(a.obj, b"s", 1, 9)
    a.repr = Repr.ntt
    key = ffi.new("uint8_t[16]")
    label = ffi.new("uint64_t[]", [9, ring.primes[0]])
    lib.prng_expand_key(
        key,
        b"vfhe 2026-10-04 RNS polynomial mul-domain row from a seed",
        b"s",
        1,
        label,
        2,
    )
    out = ffi.new("uint64_t[]", 64)
    lib.prng_expand_below(out, 64, 0, ring.primes[0], key)
    assert a.get_coeff_matrix(repr=Repr.ntt)[0] == list(out)


# --- what a Ring message may not carry ----------------------------------------


def _ring_bytes(**fields) -> bytes:
    buf = io.BytesIO()
    proto.serialize_length_prefixed(pb.Ring(**fields), buf)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        (
            {"n": 5, "split_degree": 1, "primes": [1048601], "roots": [0]},
            "power of two",
        ),
        (
            {"n": 0, "split_degree": 1, "primes": [1048601], "roots": [0]},
            "power of two",
        ),
        (
            {"n": 8, "split_degree": 3, "primes": [1048601], "roots": [0]},
            "split_degree",
        ),
        ({"n": 4, "split_degree": 1, "primes": [9], "roots": [0]}, "not a prime"),
        ({"n": 1, "split_degree": 1, "primes": [1], "roots": [1]}, "not a prime"),
        ({"n": 8, "split_degree": 1, "primes": [19], "roots": [0]}, "no NTT"),
        (
            {"n": 8, "split_degree": 1, "primes": [2**62 + 1], "roots": [0]},
            "not a prime",
        ),
    ],
)
def test_a_ring_message_with_bad_parameters_is_refused(fields, match):
    # A message may carry any degree and any moduli; the native base can build
    # transforms only for a power-of-two degree and primes below 2^62 that are
    # 1 mod 2N / split_degree.
    with pytest.raises(ValueError, match=match):
        RingCodec().decode(io.BytesIO(_ring_bytes(**fields)))


def test_a_ring_message_cannot_grow_the_pool_past_the_mask():
    from vfhe.arith.number_theory import is_prime

    n, primes, k = 16, [], 1
    while len(primes) < 65:
        p = k * 2 * n + 1
        if p < 1 << 30 and is_prime(p):
            primes.append(p)
        k += 1
    with pytest.raises(ValueError, match="at most 64 primes"):
        RingCodec().decode(
            io.BytesIO(_ring_bytes(n=n, split_degree=1, primes=primes, roots=[0] * 65))
        )
