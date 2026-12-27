# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The protocols (piop.md section 5): the reductions registered against the
relations of the toolbox. The sumcheck protocols are a subpackage,
`sumcheck`, with their round-message kernels (`sumcheck.rounds`) and the
prover's forms of a virtual oracle (`sumcheck.prover_view`)."""

from .gkr import GKR, GKR_Start, OutputTest
from .hypercube import LinearFormSum, Zerocheck
from .logup import LogUpGKR
from .lookup import Lookup
from .polynomial_identity import PolynomialIdentityTest
from .range import RangeDecomposition, ResidueRangeDecomposition
from .sparse import dense_layering
from .sumcheck import Sumcheck, SumcheckProd
from .virtual import SumDefStart, VirtualEval

__all__ = [
    "GKR",
    "GKR_Start",
    "LinearFormSum",
    "LogUpGKR",
    "Lookup",
    "OutputTest",
    "PolynomialIdentityTest",
    "RangeDecomposition",
    "ResidueRangeDecomposition",
    "SumDefStart",
    "Sumcheck",
    "SumcheckProd",
    "VirtualEval",
    "Zerocheck",
    "dense_layering",
]
