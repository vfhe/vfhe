# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""A prime field inside its extensions: which fields extend which, the
compositum of several, and the embedding of elements, vectors and tables.

[AP13] Alperin-Sheriff, Peikert. Practical Bootstrapping in Quasilinear
Time. CRYPTO 2013. ePrint 2013/372.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .base import FieldElement, FieldVector
from .impl.field.field import ExtensionField
from .impl.pmf.pseudo_mersenne import PseudoMersenneField

if TYPE_CHECKING:
    from collections.abc import Iterable


def is_extension_of_prime_field(extension: object, field: object) -> bool:
    """Say whether `extension` is an extension of the prime field `field`,
    of any degree, 1 included.

    It is when `field` has degree 1 and both are `ExtensionField`s, or both
    `PseudoMersenneField`s, over the same prime. Vectors and elements of
    `field` can then be embedded in `extension` (`embed`).
    """
    return (
        isinstance(extension, ExtensionField | PseudoMersenneField)
        and isinstance(field, type(extension))
        and extension.prime == field.prime
        and field.degree == 1
    )


def compositum(domains: Iterable) -> Any:
    """Return the compositum of `domains`, the smallest ring or field that
    contains them all [AP13, sec. 2.1.2], when it is one of them.

    For the same ring or field several times it is that one, and for a prime
    field and an extension of it the extension. Any other combination raises
    `ValueError`. An entry None stands for a domain that is not known and is
    skipped; the result is None when none is known.
    """
    found = None
    for domain in domains:
        if domain is None or domain == found:
            continue
        if found is None or is_extension_of_prime_field(domain, found):
            found = domain
        elif not is_extension_of_prime_field(found, domain):
            raise ValueError("different domains, and none contains the others")
    return found


def embed(value: Any, domain: Any) -> Any:
    """Return the image of `value` under the embedding of its field in
    `domain`: an element, a `FieldVector` or an `MLE` with the same values,
    over `domain`.

    For a vector ``[3, 5]`` over `F_p` and `F_(p^2)`, the result is the two
    elements ``3 + 0 x`` and ``5 + 0 x``. A field embeds in itself by the
    identity: a value already over `domain` is returned as it is, not
    copied. Otherwise `domain` is an extension of the value's prime field
    (`is_extension_of_prime_field`), or `ValueError` is raised.

    A value over no field, such as an integer or a ring element, is returned
    as it is, and so is any value when `domain` is None.
    """
    field = getattr(value, "field", None)
    if field is None or domain is None or field == domain:
        return value
    if not is_extension_of_prime_field(domain, field):
        raise ValueError("the value's field does not embed in this domain")
    if isinstance(value, FieldElement):
        return domain.zero + value
    if not isinstance(value, FieldVector):
        return value.embed(domain)
    # A vector over the extension may be multiplied by one over its prime
    # field, element by element: ones times `value` is `value` embedded.
    embedded = FieldVector(domain, len(value))
    embedded.add(domain.one, out=embedded)
    return embedded.mul(value, out=embedded)
