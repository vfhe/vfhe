# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
# vfhe.arith public API re-exports.
from .base import ArithParent, Field, FieldElement, FieldVector, Polynomial, Ring
from .counting import count_occurrences, histogram
from .dispatch import generic_only, set_generic_only
from .field_extension import compositum, embed, is_extension_of_prime_field
from .impl.complex.complex import ComplexPolynomial, ComplexRing
from .impl.field.field import ExtensionField, ExtensionFieldElement
from .impl.field.vector import ExtensionFieldVector
from .impl.mp.multiprecision import Multiprecision
from .impl.pmf.ntt import PseudoMersenneNTT
from .impl.pmf.pseudo_mersenne import (
    PseudoMersenneElement,
    PseudoMersenneExtensionElement,
    PseudoMersenneField,
)
from .impl.pmf.vector import PseudoMersenneVector
from .impl.pmf.vector_extension import PseudoMersenneExtensionVector
from .impl.rns.polynomial import (
    Representation,
    RNSPolynomial,
    RNSRing,
    RNSScalar,
    domain_of,
    repr,
)
from .integer_matrix import IntegerMatrix
from .mle import MLE, MLE_Basis, MLE_Variable, SparseMLE
from .number_theory import crt, gen_pseudo_mersenne_prime, is_prime
from .registry import (
    backends,
    implementations,
    register_conversion,
    registered,
    resolve,
)
from .residues import crt_lift_mod_2_128
from .ring_matrix import PolynomialMatrix, SubringMatrix
from .spec import Capability, Constraints, Domain, Spec
from .state import reset as reset_state

__all__ = [
    "MLE",
    "ArithParent",
    "Capability",
    "ComplexPolynomial",
    "ComplexRing",
    "Constraints",
    "Domain",
    "ExtensionField",
    "ExtensionFieldElement",
    "ExtensionFieldVector",
    "Field",
    "FieldElement",
    "FieldVector",
    "IntegerMatrix",
    "MLE_Basis",
    "MLE_Variable",
    "Multiprecision",
    "Polynomial",
    "PolynomialMatrix",
    "PseudoMersenneElement",
    "PseudoMersenneExtensionElement",
    "PseudoMersenneExtensionVector",
    "PseudoMersenneField",
    "PseudoMersenneNTT",
    "PseudoMersenneVector",
    "RNSPolynomial",
    "RNSRing",
    "RNSScalar",
    "Representation",
    "Ring",
    "SparseMLE",
    "Spec",
    "SubringMatrix",
    "backends",
    "compositum",
    "count_occurrences",
    "crt",
    "crt_lift_mod_2_128",
    "domain_of",
    "embed",
    "gen_pseudo_mersenne_prime",
    "generic_only",
    "histogram",
    "implementations",
    "is_extension_of_prime_field",
    "is_prime",
    "register_conversion",
    "registered",
    "repr",
    "reset_state",
    "resolve",
    "set_generic_only",
]
