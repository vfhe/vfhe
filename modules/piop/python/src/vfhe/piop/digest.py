# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Digests of transcript entries and statement fields (piop.md section 5).

Every object that can appear in a transcript entry, a statement field or an
index entry has a `digest()` method: the oracles, statements and proofs of
this package, the tables, vectors, polynomials and field elements of
`vfhe.arith`, the Merkle paths of `vfhe.crypto`. `element_digest` is the one
entry point: it digests the values that cannot carry a method -- the
primitives, the containers, a class, a protobuf message -- and calls
`digest()` on everything else.
"""

from __future__ import annotations

from typing import cast

from vfhe.crypto import (
    DigestChain,
    bytes_digest,
    chain_digest,
    hash_bytes,
    int_digest,
    str_digest,
)


def element_digest(value) -> bytes:
    """Return the 32-byte digest of a transcript entry or of a statement
    field.

    `value` can be:

    - bytes, an integer, a string or None;
    - a list, a tuple or a dictionary of values this function takes;
    - a class, which is digested by its module and name;
    - a protobuf message, which is digested by its serialization;
    - any object with a ``digest()`` method, such as a ring or field
      element, a vector, a table, an oracle or a statement.

    Bytes, integers and strings are hashed with their kind, so ``b"5"``,
    the integer 5 and the string ``"5"`` have three digests. Two cases to
    know about:

    - a list and a tuple with the same items have the same digest, and so
      do ``True`` and ``1``;
    - the digest of a ring or field element covers its value only. The same
      value in two rings, or in two fields, has one digest.

    ``docs/HASHING.md``, "Digests of values", lists what is hashed for each
    type. Raises ``TypeError`` for a value of another type.
    """
    if isinstance(value, type):
        name = f"{value.__module__}.{value.__qualname__}"
        return hash_bytes(b"class" + name.encode())
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes_digest(value)
    if isinstance(value, bool | int):
        return int_digest(value)
    if isinstance(value, str):
        return str_digest(value)
    if value is None:
        return hash_bytes(b"none")
    if isinstance(value, dict):
        parts = [b"dict"]
        for key, val in value.items():
            parts += [element_digest(key), element_digest(val)]
        return chain_digest(parts)
    if isinstance(value, list | tuple):
        chain = DigestChain().absorb(b"seq")
        return chain.absorb_packed(b"".join(element_digest(v) for v in value)).digest()
    if hasattr(value, "SerializeToString"):  # a protobuf message, e.g. a circuit
        return hash_bytes(b"proto" + value.SerializeToString())
    digest = getattr(value, "digest", None)
    if callable(digest):
        return cast("bytes", digest())
    raise TypeError(
        f"cannot digest a {type(value).__name__}; give it a digest() method"
    )
