# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for vfhe.crypto.digest: the chain h_i = H(h_{i-1} | part_i) from the
seed H("vfhe.chain"), part by part and over packed runs.
"""

import pytest
from vfhe.crypto import (
    DigestChain,
    bytes_digest,
    chain_digest,
    entropy,
    int_digest,
    str_digest,
)
from vfhe.crypto.merkle import hash_bytes


def reference_chain(parts) -> bytes:
    state = hash_bytes(b"vfhe.chain")
    for part in parts:
        state = hash_bytes(state + part)
    return state


# 32 is the last length whose link fits one BLAKE3 block, 33 the first that
# does not.
@pytest.mark.parametrize("length", [0, 1, 31, 32, 33, 64, 100, 2000])
def test_chain_matches_its_definition(length):
    parts = [entropy.bytes(length) for _ in range(5)]
    assert chain_digest(parts) == reference_chain(parts)
    if length:
        packed = DigestChain().absorb_packed(b"".join(parts), length)
        assert packed.digest() == reference_chain(parts)


def test_absorbing_a_run_is_absorbing_its_parts():
    parts = [entropy.bytes(32) for _ in range(300)]
    chain = DigestChain().absorb(b"tag").absorb_packed(bytearray(b"".join(parts)))
    assert chain.digest() == chain_digest([b"tag", *parts])


def test_any_bytes_like_part():
    part = entropy.bytes(40)
    expected = reference_chain([part])
    assert DigestChain().absorb(bytearray(part)).digest() == expected
    assert DigestChain().absorb(memoryview(part)).digest() == expected


def test_empty_chain_and_empty_run_are_the_seed():
    seed = hash_bytes(b"vfhe.chain")
    assert DigestChain().digest() == seed
    assert DigestChain().absorb_packed(b"").digest() == seed


def test_a_run_must_be_whole_parts():
    with pytest.raises(ValueError):
        DigestChain().absorb_packed(bytes(33))


def test_hash_bytes_matches_the_published_vectors():
    assert (
        hash_bytes(b"").hex()
        == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    )
    assert (
        hash_bytes(b"abc").hex()
        == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    )


def test_primitive_digests_are_tagged_by_type():
    """The digest of bytes, an integer and a string is the hash of the value
    behind the tag of its type, so equal contents of two types differ."""
    assert bytes_digest(b"5") == hash_bytes(b"bytes" + b"5")
    assert str_digest("5") == hash_bytes(b"str" + b"5")
    assert int_digest(0x35) == hash_bytes(b"int" + b"5")
    assert int_digest(-1) == hash_bytes(b"int" + b"\xff")
    assert int_digest(128) == hash_bytes(b"int" + b"\x80\x00")
    assert len({bytes_digest(b"5"), str_digest("5"), int_digest(0x35)}) == 3
    assert hash_bytes(b"5") not in {bytes_digest(b"5"), str_digest("5")}
