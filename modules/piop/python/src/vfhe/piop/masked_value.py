# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Masked values: what a verifier computes with when the prover's messages
are masked.

In a zero-knowledge run (`zero_knowledge.py`) the prover sends each exposed
message `v` as the masked message `v' = v + h`, for a committed uniform pad
`h` [FS24; DHRR26, §4]. The verifier never holds `v`, so its checks cannot
be decided as it runs: they are proven at the end, on the pad. What the
verifier's code computes with in the meantime is a `MaskedValue`.

A masked value stands for an affine function of the exposed messages: a
message itself, a sum, a multiple by a public value, a round polynomial's
value at a challenge. It holds the values that function takes under a few
*assignments* of the exposed messages, vectors both parties know (the
masked messages, the answers of the argument on the pad, the zero vector).
Arithmetic acts on each assignment's value, with the arith objects
themselves. An equality test records the difference of its two sides under
every assignment, the *residual* of that check, and is true: the argument
on the pad decides it. The product of two masked values is not affine, so
it is not computed: its result is one more exposed entry, which the prover
supplies masked, and the product is recorded as a claim on three masked
values, proven with the equality tests.

A vector or table message is read as a `MaskedVector`, and the table built
from it is a `MaskedTable`, which a verifier evaluates at the points it
holds: a masked value again.

A protocol's verifier needs nothing for this: `Transcript.read` returns
masked values in a zero-knowledge run, and the operators do the rest.
"""

from __future__ import annotations

from typing import Any


class VerificationCircuit:
    """What one run of the verifier's code on masked values recorded, in
    order: its equality tests, its products of two masked values, and the
    entries the compiler supplies.

    `equalities[j]` is `(domain, values)` for test `j`: the domain of its
    two sides and their difference, the residual, under each assignment.

    A *supplied entry* is an exposed entry that no protocol sends: the
    result of a product, or the inverse of a value required not to be zero.
    It has a value of its own under each assignment, which is not computed
    from the other values there: `supplied_entries[i]` holds assignment
    `i`'s values for these entries, in the order they are met. None stands
    for the assignment of the exposed messages themselves, the only one
    under which the entry is computed (the product of the factors, the
    inverse of the value); that is how the prover learns what to send.
    `supplied[n]` is `(domain, values)` for entry `n`.

    `products[k]` is `(domain, a, b, c)` for product `k`: the values of the
    two factors and of the result, a supplied entry, under each assignment.
    The claim that the result is the product on the exposed messages is
    proven with the equality tests.
    """

    __slots__ = ("equalities", "products", "supplied", "supplied_entries")

    def __init__(self, supplied_entries: list | None = None):
        self.equalities: list[tuple] = []
        self.products: list[tuple] = []
        self.supplied: list[tuple] = []
        self.supplied_entries: list = supplied_entries or []


class MaskedValue:
    """One element the verifier does not hold: an affine function of the
    exposed messages, by its values under the run's assignments.

    `values[k]` is the function's value under assignment `k`, an element of
    `domain`; a run that only reads the proof has no assignments and
    `values` is empty. `circuit` is where the equality tests and the
    products of the run are recorded.

    Supported: `+`, `-`, negation and `*` with a masked value or a public
    one on either side, `==`, which records the residual and returns True,
    and `require_nonzero`. The product of two masked values is a new masked
    value, recorded as a product to prove (`VerificationCircuit`). Every
    other use of the value (`!=`, an ordering, `bool`, `int`, a hash)
    raises `TypeError`, since the verifier cannot compute it.

    `is_shielded` marks a placeholder for a shielded message [DHRR26,
    Def. 4.1]. The verifier receives a shielded message as it is, so in
    most runs of its code the message is an ordinary element. Only the
    prover's first run, which lays out the pad before any message exists,
    reads a placeholder instead. That run must record the same products
    and tests as the others, so a shielded value acts as a public value:

    - its product with a masked value is a multiple of that value, and no
      product is recorded;
    - a test between two shielded values, or a shielded value and a public
      one, is not recorded;
    - `require_nonzero` records nothing.
    """

    __slots__ = ("circuit", "domain", "is_shielded", "values")

    # Equality is defined, and it is not an equivalence a hash could follow.
    __hash__ = None  # type: ignore[assignment]

    def __init__(
        self,
        values: tuple,
        domain: Any,
        circuit: VerificationCircuit,
        is_shielded: bool = False,
    ):
        self.values = values
        self.domain = domain
        self.circuit = circuit
        self.is_shielded = is_shielded

    def _values_of(self, other: Any) -> tuple:
        """`other` under each assignment: its own values for a masked value
        of this run, the same public value under every assignment
        otherwise."""
        if type(other) is MaskedValue:
            if other.circuit is not self.circuit:
                raise ValueError("masked values of two runs do not combine")
            if other.domain is not self.domain and other.domain != self.domain:
                raise NotImplementedError(
                    "masked values of two domains do not combine: maps from "
                    "one domain to another are not compiled yet"
                )
            return other.values
        return (other,) * len(self.values)

    def _with(self, values: tuple, other: Any = None) -> MaskedValue:
        """Return the masked value with `values` that an operation on this
        value and `other` gives. It is shielded when the verifier holds both
        operands (`_both_shielded_with`)."""
        return MaskedValue(
            values, self.domain, self.circuit, self._both_shielded_with(other)
        )

    def _both_shielded_with(self, other: Any) -> bool:
        """Say whether the verifier holds both this value and `other`: this
        value is shielded, and `other` is shielded or public."""
        return self.is_shielded and (
            type(other) is not MaskedValue or other.is_shielded
        )

    def __add__(self, other: Any) -> MaskedValue:
        return self._with(
            tuple(
                a + b for a, b in zip(self.values, self._values_of(other), strict=True)
            ),
            other,
        )

    def __radd__(self, other: Any) -> MaskedValue:
        return self._with(tuple(other + a for a in self.values))

    def __sub__(self, other: Any) -> MaskedValue:
        return self._with(
            tuple(
                a - b for a, b in zip(self.values, self._values_of(other), strict=True)
            ),
            other,
        )

    def __rsub__(self, other: Any) -> MaskedValue:
        return self._with(tuple(other - a for a in self.values))

    def __neg__(self) -> MaskedValue:
        return self._with(tuple(-a for a in self.values))

    def __mul__(self, other: Any) -> MaskedValue:
        if type(other) is MaskedValue:
            if self.is_shielded or other.is_shielded:
                # The verifier holds a shielded value, so this is a multiple
                # by a scalar it knows: there is no product to prove.
                values = zip(self.values, self._values_of(other), strict=True)
                return self._with(tuple(a * b for a, b in values), other)
            return self._product(other)
        return self._with(tuple(a * other for a in self.values))

    def __rmul__(self, other: Any) -> MaskedValue:
        return self._with(tuple(other * a for a in self.values))

    def _supply(self, computed: tuple) -> MaskedValue:
        """Return the next supplied entry: its own value under each
        assignment, or the entry of `computed` under the assignment that
        computes it. `computed` has one value per assignment."""
        circuit = self.circuit
        n = len(circuit.supplied)
        values = tuple(
            value if entries is None else entries[n]
            for value, entries in zip(computed, circuit.supplied_entries, strict=True)
        )
        circuit.supplied.append((self.domain, values))
        return MaskedValue(values, self.domain, circuit)

    def _product(self, other: MaskedValue) -> MaskedValue:
        """Record the product of this value and `other` and return its
        result, a supplied entry."""
        others = self._values_of(other)
        result = self._supply(
            tuple(a * b for a, b in zip(self.values, others, strict=True))
        )
        self.circuit.products.append((self.domain, self.values, others, result.values))
        return result

    def require_nonzero(self) -> None:
        """Record that this value, an element of a field, is not zero.

        The inverse is a supplied entry, and `value * inverse == 1` is
        recorded as a product and an equality test. Under the assignment
        that computes it, the inverse of zero is taken to be zero, so that
        the test then fails. Nothing is recorded for a shielded value,
        which the verifier tests itself.
        """
        if self.is_shielded:
            return
        inverse = self._supply(tuple(a.inverse() if a else a for a in self.values))
        _ = self * inverse == self.domain.one

    def __eq__(self, other: object) -> bool:
        """Record that this value must equal `other`, and return True.

        The test is not decided here: its residual, this value minus
        `other` under each assignment, joins `circuit.equalities`, and the
        argument on the pad proves that every recorded residual vanishes on
        the exposed messages. A test between two shielded values
        is not recorded: the verifier decides it on the values themselves.
        """
        if self._both_shielded_with(other):
            return True
        self.circuit.equalities.append((self.domain, (self - other).values))
        return True

    def _unsupported(self, *_: Any) -> Any:
        raise TypeError(
            "a masked value supports +, -, * and ==; the verifier does not "
            "hold the value itself"
        )

    __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _unsupported  # type: ignore[assignment]
    __bool__ = __int__ = __index__ = __truediv__ = __rtruediv__ = _unsupported


class MaskedVector:
    """The entries of an exposed vector or table message, which the verifier
    does not hold: `values[k]` is the `FieldVector` of `count` entries over
    `field` under assignment `k`.

    It has no arithmetic. A verifier builds a table from it
    (`table_from_message` returns a `MaskedTable`) and evaluates that.
    """

    __slots__ = ("circuit", "count", "field", "values")

    def __init__(
        self, values: tuple, field: Any, count: int, circuit: VerificationCircuit
    ):
        self.values = values
        self.field = field
        self.count = count
        self.circuit = circuit

    def __len__(self) -> int:
        return self.count


class MaskedTable:
    """A multilinear table whose entries are an exposed message: the table
    over `variables` under each assignment (`tables[k]`, an `MLE` over
    `field`).

    It answers what a verifier asks of a table it was sent: `evaluate` at
    public values, which is linear in the entries, and `constant`, the
    masked value of a table with no variable left. Everything else an `MLE`
    offers needs the entries and is not here.
    """

    __slots__ = ("circuit", "field", "tables", "variables")

    #: A table of field elements, as `MLE.ring` says for one.
    ring = None

    def __init__(
        self, tables: tuple, variables: list, field: Any, circuit: VerificationCircuit
    ):
        self.tables = tables
        self.variables = list(variables)
        self.field = field
        self.circuit = circuit

    @property
    def num_vars(self) -> int:
        return len(self.variables)

    @property
    def table(self) -> Any:
        """The entries, which a verifier does not hold."""
        raise NotImplementedError(
            "the entries of a masked table are not the verifier's to read: a "
            "verifier that lifts or compares them is not compiled yet"
        )

    def evaluate(self, point: dict | list, in_place: bool = False) -> MaskedTable:
        """Return the table with the variables of `point` bound to its
        values, which the verifier holds: a dict from variables to values,
        or the values of all the variables in order. Never in place."""
        if not isinstance(point, dict):
            point = dict(zip(self.variables, point, strict=True))
        if any(type(value) is MaskedValue for value in point.values()):
            raise TypeError(
                "a masked table is evaluated at values the verifier holds; "
                "its value at a masked point is not affine"
            )
        tables = tuple(
            table.evaluate(dict(point), in_place=False) for table in self.tables
        )
        remaining = [v for v in self.variables if v not in point]
        return MaskedTable(tables, remaining, self.field, self.circuit)

    def constant(self) -> MaskedValue:
        """Return the value of a table with no variable left."""
        if self.variables:
            raise ValueError(f"the table still has {self.num_vars} variables")
        return MaskedValue(
            tuple(table.constant() for table in self.tables), self.field, self.circuit
        )

    def digest(self) -> bytes:
        raise TypeError("a masked table has no digest: the verifier does not hold it")
