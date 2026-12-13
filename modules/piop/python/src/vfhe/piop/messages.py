# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Oracle messages: how a table the prover sends as an oracle travels.

In the ideal model an oracle message is the table itself: the prover writes
its entries to the transcript and both parties name it through a plain
`TableOracle`. A commitment scheme replaces that message by a commitment
and the evaluation claims on it by its evaluation protocol; a scheme
supplies that variant by overriding `send` and `receive`. The protocols that
send tables take one of these objects and are otherwise the same in both
models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vfhe.arith import MLE, FieldVector
from vfhe.arith.mle import vector_table
from vfhe.crypto import hash_bytes

from .masked_value import MaskedTable, MaskedVector
from .message_space import MessageSpace
from .oracle import Oracle, TableOracle

if TYPE_CHECKING:
    from .party import Prover, Verifier


def table_message(table: MLE) -> FieldVector | tuple:
    """Return the message that carries the entries of `table`: its
    `FieldVector` for a field table (`vector_table`), else a tuple of its
    entries. `table_from_message` reads it back.

    For a field table the message is the table's own vector, not a copy, so
    the table must not be written to after it is sent.
    """
    return table.table if vector_table(table) else tuple(table.table)


def table_from_message(
    message: FieldVector | tuple | MaskedVector, variables: list, field: Any
) -> Any:
    """Build the table over `field` with `variables` from a message that
    `table_message` wrote.

    `message` must be in the message space
    ``MessageSpace.table_entries(field, 2^len(variables))``, which a
    verifier names when it reads the message. In a zero-knowledge run the
    message is a `MaskedVector` and the table a `MaskedTable`.
    """
    if isinstance(message, MaskedVector):
        tables = tuple(
            MLE(field=field, variables=variables, evaluations=vector)
            for vector in message.values
        )
        return MaskedTable(tables, variables, field, message.circuit)
    if isinstance(message, FieldVector):
        return MLE(field=field, variables=variables, evaluations=message)
    return MLE(field=field, variables=variables, evaluations=list(message))


class OracleMessages:
    """The ideal model: the table's entries are the message.

    `send` and `receive` are the two halves of one message under one
    transcript label. Each party gets its own oracle: the prover's names its
    table, the verifier's a table built from the entries it read, over the
    variables it passes (`MLE_Variable`s compare by identity, so each party
    uses its own).
    """

    def digest(self) -> bytes:
        """What a transcript absorbs for the way tables travel: the ideal
        model has no parameters."""
        return hash_bytes(b"oracle-messages")

    def send(self, prover: Prover, label: str, table: MLE) -> Oracle:
        """Write `table` under `label` and return the prover's oracle to it."""
        prover.iop.transcript.write(label, table_message(table))
        return TableOracle(table)

    async def receive(
        self, verifier: Verifier, label: str, variables: list, field: Any
    ) -> Oracle:
        """Read the table sent under `label`, a table over `field` with
        `variables`, and return the verifier's oracle to it."""
        table = table_from_message(
            await verifier.iop.transcript.read(
                label, MessageSpace.table_entries(field, 1 << len(variables))
            ),
            variables,
            field,
        )
        return TableOracle(table)
