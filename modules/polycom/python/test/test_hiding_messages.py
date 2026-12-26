# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the oracles a protocol sends during a run, committed under
hiding schemes (`BasefoldMessages`): the two lookup protocols on a committed
oracle, in plain and in zero-knowledge runs, with every table committed or
the smallest sent as its entries; what a zero-knowledge proof shows of the
tables; every changed message; one opening per commitment; and the scheme
digest, which tells a hiding scheme from a plain one."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from vfhe.arith import MLE, Field, FieldVector, MLE_Variable, PseudoMersenneField
from vfhe.crypto import DIGEST_LEN, chain_digest, int_digest
from vfhe.piop import (
    IOP,
    IdealPadCommitment,
    OracleKind,
    Proof,
    Relation_Eval,
    Statement,
)
from vfhe.piop.protocols import LogUpGKR, Lookup, Sumcheck, VirtualEval
from vfhe.piop.relations import Relation_Lookup, Relation_Sum
from vfhe.polycom import (
    Basefold,
    BasefoldEval,
    BasefoldMessages,
    FieldFoldableRS,
    InterleavedReedSolomonCommitment,
    LayerAnswers,
    basefold_messages,
)

if TYPE_CHECKING:
    from vfhe.piop.zero_knowledge import ZK_Verifier

BETA = 8
LOG_BETA = 3
NUM_VARS = 6

#: The most variables a table of either lookup has here: the layered
#: fingerprints have one or two more than the oracle.
LARGEST = 8

#: The general code's `k0`, and the `k0 / 2` columns a proof may open.
K0, REP = 8, 4

PROTOCOLS = [Lookup, LogUpGKR]

#: A table each protocol sends before its first challenge, the same in every
#: run on one oracle, and its variables.
FIRST_TABLE = {Lookup: ("lookup/read_ts", NUM_VARS), LogUpGKR: ("logup/m3", LOG_BETA)}

PADS = {
    "ideal": IdealPadCommitment,
    "reed-solomon": lambda: InterleavedReedSolomonCommitment(queries=16),
}


@pytest.fixture(scope="module")
def field() -> Field:
    return PseudoMersenneField.generate(260, two_adicity=8)


def _code(field: Field) -> FieldFoldableRS:
    """Return a general code that serves hiding tables of 3 to `LARGEST`
    variables."""
    return FieldFoldableRS(field, k0=K0, c=4, d=LARGEST + 1 - LOG_BETA)


def _messages(
    field: Field, sent: tuple[int, ...] = (), hiding: bool = True
) -> BasefoldMessages:
    """Return messages for every table size of the lookups, those in `sent`
    sent as entries."""
    smallest = LOG_BETA if hiding else LOG_BETA + 1
    sizes = [n for n in range(smallest, LARGEST + 1) if n not in sent]
    built = BasefoldMessages.from_code(_code(field), sizes, hiding=hiding)
    return BasefoldMessages(list(built.schemes.values()), sent=sent)


def _entries(top: int = BETA - 1) -> list[int]:
    """Return the looked-up entries, all below `BETA` but the last, `top`."""
    return [*(i * i * i % 7 for i in range((1 << NUM_VARS) - 1)), top]


class _LookupRun:
    """A lookup claim on an oracle committed under the hiding scheme of its
    size, and the IOPs that prove and verify it with `messages`."""

    def __init__(
        self,
        field: Field,
        protocol: type,
        messages: BasefoldMessages,
        entries: list[int],
        evals: list[BasefoldEval] | None = None,
    ):
        self.field, self.protocol, self.messages = field, protocol, messages
        #: The evaluation protocol of each scheme, with `REP` queries unless
        #: given.
        self.evals = evals or [
            BasefoldEval(scheme, rep=REP) for scheme in messages.schemes.values()
        ]
        variables = [MLE_Variable(f"m{i}") for i in range(NUM_VARS)]
        self.table = MLE(
            field=field, variables=variables, evaluations=[field(v) for v in entries]
        )
        self.oracle, _ = messages.schemes[NUM_VARS].commit(self.table)
        self.statement = Statement(Relation_Lookup(BETA), oracles=[self.oracle])

    def iop(self, pad: Any = None, fiat_shamir: bool = True) -> IOP:
        """Return a new IOP, zero-knowledge when a pad commitment is given."""
        iop = IOP(domain=self.field, fiat_shamir=fiat_shamir, zero_knowledge=pad)
        iop.register(Relation_Lookup, self.protocol(self.field, messages=self.messages))
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        for evaluation in self.evals:
            iop.register(Relation_Eval, evaluation)
        iop.prover.witnesses[self.oracle] = self.table
        return iop


@pytest.mark.parametrize("sent", [(), (LOG_BETA,)], ids=["committed", "smallest-sent"])
@pytest.mark.parametrize("pad", PADS)
@pytest.mark.parametrize("protocol", PROTOCOLS, ids=lambda p: p.__name__)
def test_a_lookup_over_hidden_tables_is_proven_in_zero_knowledge(
    field, protocol, pad, sent
):
    messages = _messages(field, sent)
    for top, holds in ((BETA - 1, True), (BETA, False)):
        run = _LookupRun(field, protocol, messages, _entries(top))
        # The ideal pad commitment is one object the two parties share.
        prover_pad = PADS[pad]()
        verifier_pad = prover_pad if pad == "ideal" else PADS[pad]()
        proof = run.iop(prover_pad).prove(run.statement)
        assert run.iop(verifier_pad).verify(run.statement, proof) == holds


@pytest.mark.parametrize("fiat_shamir", [False, True])
@pytest.mark.parametrize("protocol", PROTOCOLS, ids=lambda p: p.__name__)
def test_a_lookup_over_hidden_tables_is_proven_in_a_plain_run(
    field, protocol, fiat_shamir
):
    messages = _messages(field)
    for top, holds in ((BETA - 1, True), (BETA, False)):
        run = _LookupRun(field, protocol, messages, _entries(top))
        assert run.iop(fiat_shamir=fiat_shamir).run(run.statement) == holds


# --- what a proof shows -----------------------------------------------------


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=lambda p: p.__name__)
def test_a_sent_oracle_shows_a_fresh_root(field, protocol):
    label, _ = FIRST_TABLE[protocol]
    for hiding in (True, False):
        # LogUp's only table is too small for the plain schemes.
        if not hiding and protocol is LogUpGKR:
            continue
        sent = () if hiding else (LOG_BETA,)
        run = _LookupRun(field, protocol, _messages(field, sent, hiding), _entries())
        roots = [dict(run.iop().prove(run.statement).messages)[label] for _ in "ab"]
        assert all(isinstance(r, bytes) and len(r) == DIGEST_LEN for r in roots)
        # The table is the same in both proofs: a plain root shows that.
        assert (roots[0] != roots[1]) == hiding


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=lambda p: p.__name__)
def test_the_entries_of_a_table_sent_as_it_is_are_masked(field, protocol):
    messages = _messages(field, (LOG_BETA,))
    run = _LookupRun(field, protocol, messages, _entries())
    clear = dict(run.iop().prove(run.statement).messages)
    proof = dict(run.iop(IdealPadCommitment()).prove(run.statement).messages)
    label = "lookup/final_cts" if protocol is Lookup else "logup/m3"
    for shown in (clear[label], proof[label]):
        assert isinstance(shown, FieldVector) and len(shown) == BETA
    assert clear[label] != proof[label]


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=lambda p: p.__name__)
def test_only_the_basefold_messages_and_the_roots_are_sent_as_they_are(field, protocol):
    # Every other message of the protocols is exposed, so it is masked.
    run = _LookupRun(field, protocol, _messages(field), _entries())
    iop = run.iop(IdealPadCommitment())
    exposed = iop.loop.run_until_complete(
        cast("ZK_Verifier", iop.verifier).exposed_message_space(run.statement)
    ).spaces
    proof = run.iop(IdealPadCommitment()).prove(run.statement)
    shown = [
        (label, message)
        for label, message in proof.messages
        if label not in exposed and not label.startswith("zk/")
    ]
    assert any(label == FIRST_TABLE[protocol][0] for label, _ in shown)
    for label, message in shown:
        if not label.startswith("basefold"):
            assert isinstance(message, bytes) and len(message) == DIGEST_LEN, label


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=lambda p: p.__name__)
def test_a_commitment_is_opened_by_one_bundle_of_a_run(field, protocol, monkeypatch):
    # Its encoding randomness covers the queries of one evaluation proof.
    opened = []
    real = BasefoldEval._prove_batch

    async def recording(self, prover, statements):
        commitments = {id(s.oracles[0].commitment): s for s in statements}
        opened.extend(s.oracles[0].commitment for s in commitments.values())
        return await real(self, prover, statements)

    monkeypatch.setattr(BasefoldEval, "_prove_batch", recording)
    run = _LookupRun(field, protocol, _messages(field), _entries())
    run.iop(IdealPadCommitment()).prove(run.statement)
    assert run.oracle.commitment in opened
    assert len(opened) >= 2
    assert len({id(c) for c in opened}) == len(opened)


def test_tables_committed_without_hiding_are_refused_in_zero_knowledge(field):
    plain = _messages(field, (LOG_BETA,), hiding=False)
    run = _LookupRun(field, Lookup, plain, _entries())
    with pytest.raises(NotImplementedError, match="not written for zero-knowledge"):
        run.iop(IdealPadCommitment()).prove(run.statement)
    # Also when the plain schemes' evaluation protocols are not registered:
    # the root of a plain commitment is not a shielded message.
    hiding = _LookupRun(field, Lookup, _messages(field), _entries())
    iop = hiding.iop(IdealPadCommitment())
    iop.register(Relation_Lookup, Lookup(field, messages=plain))
    with pytest.raises(NotImplementedError, match="lookup/read_ts"):
        iop.prove(hiding.statement)


# --- changed messages -------------------------------------------------------


def _changed(message: Any) -> Any:
    """Return a copy of `message` with one element, byte or symbol changed,
    or for an empty tuple one element added."""
    if message == ():
        return (1,)
    if isinstance(message, bytes):
        return bytes([message[0] ^ 1]) + message[1:]
    if isinstance(message, FieldVector):
        changed = message.copy()
        changed[0] = changed[0] + 1
        return changed
    if isinstance(message, MLE):
        return MLE(
            field=message.field,
            variables=message.variables,
            evaluations=_changed(message.table),
        )
    if isinstance(message, LayerAnswers):
        leaves = (_changed(message.leaves[0]), *message.leaves[1:])
        return LayerAnswers(leaves, message.multiproof, message.salts)
    if isinstance(message, (tuple, list)):
        at = next(i for i, part in enumerate(message) if not _is_empty(part))
        parts = [*message[:at], _changed(message[at]), *message[at + 1 :]]
        return type(message)(parts)
    return message + 1


def _is_empty(message: Any) -> bool:
    """Say whether `message` is a part of no elements."""
    return isinstance(message, (tuple, list, bytes)) and len(message) == 0


@pytest.fixture(scope="module")
def shared_proof(field) -> tuple[_LookupRun, Proof]:
    """One zero-knowledge proof of a LogUp lookup over hidden tables."""
    run = _LookupRun(field, LogUpGKR, _messages(field), _entries())
    return run, run.iop(PADS["reed-solomon"]()).prove(run.statement)


# The pad, the table's root, the lookup's messages, two basefold proofs and
# the argument on the pad.
LOGUP_MESSAGES = 49


@pytest.mark.parametrize("position", range(LOGUP_MESSAGES))
def test_a_changed_message_is_rejected(shared_proof, position):
    run, proof = shared_proof
    messages = list(proof.messages)
    assert len(messages) == LOGUP_MESSAGES
    label, message = messages[position]
    messages[position] = (label, _changed(message))
    pad = PADS["reed-solomon"]()
    assert not run.iop(pad).verify(run.statement, Proof(messages))


def test_the_shared_proof_is_accepted(shared_proof):
    run, proof = shared_proof
    assert run.iop(PADS["reed-solomon"]()).verify(run.statement, proof)


# --- the schemes ------------------------------------------------------------


def test_hiding_messages_from_one_code_commit_to_half_of_what_it_encodes(field):
    code = _code(field)
    messages = BasefoldMessages.from_code(code, [3, 8, 5], hiding=True)
    assert sorted(messages.schemes) == [3, 5, 8]
    for num_vars, scheme in messages.schemes.items():
        assert scheme.hiding and scheme.committed_table_size == 1 << num_vars
        assert scheme.code.k0 == K0 and scheme.code.k_d == 2 << num_vars
    for num_vars in (2, 9):
        with pytest.raises(ValueError, match=r"n in \[3, 8\]"):
            BasefoldMessages.from_code(code, [num_vars], hiding=True)


def test_the_digest_tells_a_hiding_scheme_from_a_plain_one(field):
    code = _code(field)
    plain, hiding = Basefold(code), Basefold(code, hiding=True)
    assert plain.digest() != hiding.digest()
    # A plain scheme's digest is that of its code and its schedule.
    parts = [b"basefold", code.digest(), *(int_digest(1) for _ in range(code.d))]
    assert plain.digest() == chain_digest(parts)

    def registry(scheme: Basefold) -> bytes:
        iop = IOP(domain=field, fiat_shamir=True)
        iop.register(Relation_Eval, BasefoldEval(scheme, rep=REP))
        return iop.registry_digest()

    assert registry(plain) != registry(hiding)


def test_messages_with_chosen_parameters_prove_a_lookup(field):
    # At 10 bits the lookup's larger tables have hiding parameters; the
    # smaller ones are sent as entries, masked.
    messages, evals = basefold_messages(
        field, range(LOG_BETA, LARGEST + 1), 10, hiding=True
    )
    assert sorted(messages.schemes) == [6, 7, 8] and messages.sent == {3, 4, 5}
    for protocol in evals:
        assert protocol.scheme.hiding and 2 * protocol.rep <= protocol.code.k0
    pad = IdealPadCommitment()
    for top, holds in ((BETA - 1, True), (BETA, False)):
        run = _LookupRun(field, Lookup, messages, _entries(top), evals)
        proof = run.iop(pad).prove(run.statement)
        assert run.iop(pad).verify(run.statement, proof) == holds
