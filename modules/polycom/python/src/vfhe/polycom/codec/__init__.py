# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The message types of `vfhe.polycom` in a proof's bytes:
`LayerAnswersCodec`, which a `vfhe.piop.codec.ProofCodec` is built with to
write and read proofs that hold openings."""

from .layer_answers import LayerAnswersCodec

__all__ = ["LayerAnswersCodec"]
