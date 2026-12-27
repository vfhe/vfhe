# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""BLAKE3 written from its specification, for the crypto tests: the plain
hash and the keyed hash of a message of any length, 32 bytes of output. It
shares no code with the library, so a test that compares the two checks the
library's flags, keys and block handling. Tests reach it through the
`reference` fixture.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

_IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
_PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_CHUNK_START, _CHUNK_END, _PARENT, _ROOT, _KEYED_HASH = 1, 2, 4, 8, 16
_BLOCK, _CHUNK = 64, 1024
_MASK = 0xFFFFFFFF


def _rotate_right(x: int, n: int) -> int:
    return (x >> n) | (x << (32 - n)) & _MASK


def _mix(v: list[int], a: int, b: int, c: int, d: int, x: int, y: int) -> None:
    v[a] = (v[a] + v[b] + x) & _MASK
    v[d] = _rotate_right(v[d] ^ v[a], 16)
    v[c] = (v[c] + v[d]) & _MASK
    v[b] = _rotate_right(v[b] ^ v[c], 12)
    v[a] = (v[a] + v[b] + y) & _MASK
    v[d] = _rotate_right(v[d] ^ v[a], 8)
    v[c] = (v[c] + v[d]) & _MASK
    v[b] = _rotate_right(v[b] ^ v[c], 7)


def _compress(
    chaining: tuple[int, ...], block: bytes, counter: int, length: int, flags: int
) -> tuple[int, ...]:
    """The first 8 words of the compression function's output."""
    m = [int.from_bytes(block[4 * i : 4 * i + 4], "little") for i in range(16)]
    v = [*chaining, *_IV[:4], counter & _MASK, counter >> 32, length, flags]
    for round_index in range(7):
        _mix(v, 0, 4, 8, 12, m[0], m[1])
        _mix(v, 1, 5, 9, 13, m[2], m[3])
        _mix(v, 2, 6, 10, 14, m[4], m[5])
        _mix(v, 3, 7, 11, 15, m[6], m[7])
        _mix(v, 0, 5, 10, 15, m[8], m[9])
        _mix(v, 1, 6, 11, 12, m[10], m[11])
        _mix(v, 2, 7, 8, 13, m[12], m[13])
        _mix(v, 3, 4, 9, 14, m[14], m[15])
        if round_index < 6:
            m = [m[i] for i in _PERMUTATION]
    return tuple(v[i] ^ v[i + 8] for i in range(8))


def _to_bytes(words: tuple[int, ...]) -> bytes:
    return b"".join(word.to_bytes(4, "little") for word in words)


def _chunk(
    key: tuple[int, ...], data: bytes, counter: int, flags: int, is_root: bool
) -> tuple[int, ...]:
    blocks = [data[i : i + _BLOCK] for i in range(0, len(data), _BLOCK)] or [b""]
    chaining = key
    for i, block in enumerate(blocks):
        block_flags = flags
        if i == 0:
            block_flags |= _CHUNK_START
        if i == len(blocks) - 1:
            block_flags |= _CHUNK_END | (_ROOT if is_root else 0)
        padded = block.ljust(_BLOCK, b"\0")
        chaining = _compress(chaining, padded, counter, len(block), block_flags)
    return chaining


def _subtree(
    key: tuple[int, ...], data: bytes, counter: int, flags: int, is_root: bool
) -> tuple[int, ...]:
    if len(data) <= _CHUNK:
        return _chunk(key, data, counter, flags, is_root)
    chunks = -(-len(data) // _CHUNK)
    left_chunks = 1 << ((chunks - 1).bit_length() - 1)
    split = left_chunks * _CHUNK
    left = _subtree(key, data[:split], counter, flags, False)
    right = _subtree(key, data[split:], counter + left_chunks, flags, False)
    parent_flags = flags | _PARENT | (_ROOT if is_root else 0)
    return _compress(key, _to_bytes(left + right), 0, _BLOCK, parent_flags)


def blake3(data: bytes) -> bytes:
    """The 32-byte BLAKE3 hash of `data`."""
    return _to_bytes(_subtree(_IV, data, 0, 0, True))


def blake3_keyed(key: bytes, data: bytes) -> bytes:
    """The 32-byte BLAKE3 keyed hash of `data` under the 32-byte `key`."""
    if len(key) != 32:
        raise ValueError("a BLAKE3 key is 32 bytes")
    words = tuple(int.from_bytes(key[4 * i : 4 * i + 4], "little") for i in range(8))
    return _to_bytes(_subtree(words, data, 0, _KEYED_HASH, True))


def padded_key(name: bytes) -> bytes:
    """The key the library makes of `name`: its bytes, zero-padded to 32."""
    if len(name) > 32:
        raise ValueError("a key name holds at most 32 bytes")
    return name.ljust(32, b"\0")


@pytest.fixture
def reference() -> SimpleNamespace:
    """The reference functions: `blake3`, `blake3_keyed` and `padded_key`."""
    return SimpleNamespace(
        blake3=blake3, blake3_keyed=blake3_keyed, padded_key=padded_key
    )
