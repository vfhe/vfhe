# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The byte encoding of proofs: `ProofCodec`, a `vfhe.util.io` codec, and
the encoding of the prover messages it is made of.

A proof is written without its labels, as a header naming the rings and
fields of its messages, then the messages as tagged values
(`vfhe.piop.codec.message` has the format). A reader passes its own rings
and fields, and gets a proof it can verify.

A package whose protocols send a message type of its own gives it a
`MessageTypeCodec`, and a `ProofCodec` is built with the codecs of the
types its proofs hold: `vfhe.polycom.codec.LayerAnswersCodec` for the
openings of `vfhe.polycom`.
"""

from .message import (
    MAX_DEPTH,
    MESSAGE_TYPE_TAGS,
    MessageReader,
    MessageTypeCodec,
    MessageWriter,
)
from .proof import HEADER_GROUP, ProofCodec, label_first_component

__all__ = [
    "HEADER_GROUP",
    "MAX_DEPTH",
    "MESSAGE_TYPE_TAGS",
    "MessageReader",
    "MessageTypeCodec",
    "MessageWriter",
    "ProofCodec",
    "label_first_component",
]
