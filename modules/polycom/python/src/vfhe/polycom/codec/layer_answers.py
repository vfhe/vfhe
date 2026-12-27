# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""`LayerAnswersCodec`: the answers of one committed layer in a proof's bytes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vfhe.arith import FieldVector, RNSPolynomial
from vfhe.piop.codec import MessageTypeCodec
from vfhe.polycom.basefold import LayerAnswers

if TYPE_CHECKING:
    from vfhe.piop.codec import MessageReader, MessageWriter


class LayerAnswersCodec(MessageTypeCodec):
    """A `LayerAnswers` under the tag ``0x40``: its leaves as one value, a
    tuple with one word per codeword, then the multiproof and the salts,
    each as a count and that many bytes.

    A word of a field code is written as a field vector, and a word of a
    ring code, a list of ring elements, as the tuple of them. A `LayerAnswers`
    with leaves of another form is not written, and not read. The multiproof
    takes 32 bytes per digest, and its count is the number of bytes.
    """

    tag = 0x40
    type = LayerAnswers

    def write(self, message: LayerAnswers, writer: MessageWriter) -> None:
        leaves = message.leaves
        if type(leaves) is not tuple or not all(_is_word(word) for word in leaves):
            raise TypeError(
                "the leaves of a LayerAnswers are a tuple of words, each a field "
                "vector or a list of ring elements"
            )
        writer.write(
            tuple(tuple(word) if type(word) is list else word for word in leaves)
        )
        for data in (message.multiproof, message.salts):
            if type(data) is not bytes:
                raise TypeError("the multiproof and the salts are bytes")
            writer.write_count(len(data))
            writer.write_bytes(data)

    def read(self, reader: MessageReader) -> LayerAnswers:
        written = reader.read()
        if type(written) is not tuple:
            raise ValueError("malformed proof: the leaves of a layer are not a tuple")
        leaves = tuple(list(word) if type(word) is tuple else word for word in written)
        if not all(_is_word(word) for word in leaves):
            raise ValueError("malformed proof: leaves that are not words")
        multiproof = reader.read_bytes(reader.read_count())
        salts = reader.read_bytes(reader.read_count())
        return LayerAnswers(leaves, multiproof, salts)


def _is_word(word: object) -> bool:
    """Say whether `word` has the form of a word of leaves: a field vector,
    or a list of ring elements."""
    return isinstance(word, FieldVector) or (
        type(word) is list and all(isinstance(e, RNSPolynomial) for e in word)
    )
