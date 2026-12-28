# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
# vfhe.polycom public API re-exports.
from .basefold import (
    Basefold,
    BasefoldCommitment,
    BasefoldEval,
    BasefoldMessages,
    BasefoldOpening,
    LayerAnswers,
    pair_digest,
)
from .batchfold import BatchFoldEval
from .code import (
    DEFAULT_SEED,
    DISTANCE_BOUNDS,
    INSTANTIATIONS,
    FoldableRS,
    batch_inverse,
    bit_reverse,
    bit_reverse_permutation,
    foldable_relative_distance,
)
from .field_code import ROOT_FIELDS, TWIST_FIELDS, FieldFoldableRS
from .pad_commitment import InterleavedReedSolomonCommitment
from .parameters import (
    WHIR_REGIMES,
    BasefoldParameters,
    WhirParameters,
    basefold_messages,
    basefold_parameters,
    whir_messages,
    whir_parameters,
)
from .queries import query_positions
from .reed_solomon import (
    SmoothReedSolomon,
    embed_in_extension,
    is_extension_of_prime_field,
)
from .whir import (
    Whir,
    WhirCommitment,
    WhirEval,
    WhirMessages,
    WhirOpening,
    whir_proximity,
    whir_soundness_error,
)

__all__ = [
    "DEFAULT_SEED",
    "DISTANCE_BOUNDS",
    "INSTANTIATIONS",
    "ROOT_FIELDS",
    "TWIST_FIELDS",
    "WHIR_REGIMES",
    "Basefold",
    "BasefoldCommitment",
    "BasefoldEval",
    "BasefoldMessages",
    "BasefoldOpening",
    "BasefoldParameters",
    "BatchFoldEval",
    "FieldFoldableRS",
    "FoldableRS",
    "InterleavedReedSolomonCommitment",
    "LayerAnswers",
    "SmoothReedSolomon",
    "Whir",
    "WhirCommitment",
    "WhirEval",
    "WhirMessages",
    "WhirOpening",
    "WhirParameters",
    "basefold_messages",
    "basefold_parameters",
    "batch_inverse",
    "bit_reverse",
    "bit_reverse_permutation",
    "embed_in_extension",
    "foldable_relative_distance",
    "is_extension_of_prime_field",
    "pair_digest",
    "query_positions",
    "whir_messages",
    "whir_parameters",
    "whir_proximity",
    "whir_soundness_error",
]
