# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the piop tests, and the masked repetition of their
runs.

With ``VFHE_MASKED_RUNS=1`` in the environment, every run a piop test makes
(`IOP.run`, or `IOP.prove` then `IOP.verify`) is made a second time after
the test's body, as a zero-knowledge run with masked messages and the ideal
pad commitment, over the same statement, registry and witnesses. The two
verdicts must agree. That is the claim that a protocol needs no change to
be compiled, tested on every protocol the suites exercise. A run the
compiler refuses with `NotImplementedError` is counted, not failed; any
other exception, and a different verdict, fail the test at its teardown.
The counts are printed at the end of the session.
"""

from __future__ import annotations

import os
from collections import Counter
from typing import TYPE_CHECKING, Any

import pytest
from vfhe.arith import Field, FieldVector, Ring
from vfhe.piop import (
    IOP,
    FS_Verifier,
    IdealPadCommitment,
    Proof,
    Prover,
    Rejection,
    Statement,
    Verifier,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: Whether the runs of the tests are repeated with masked messages.
MASKED_RUNS = os.environ.get("VFHE_MASKED_RUNS", "0") not in ("", "0")

#: How the masked repetitions of the session ended, by outcome.
_masked_outcomes: Counter = Counter()


def _plain(iop: IOP) -> bool:
    """Say whether `iop` is a run the masked repetition can stand in for:
    not zero-knowledge already, the library's own parties, a ring or a
    field as its domain."""
    return (
        iop.zero_knowledge is None
        and type(iop.prover) is Prover
        and type(iop.verifier) in (Verifier, FS_Verifier)
        and isinstance(iop.domain, Ring | Field)
    )


def _masked_twin(iop: IOP, scheme: IdealPadCommitment) -> IOP:
    """Return a zero-knowledge IOP with the registry and the witnesses of
    `iop`."""
    twin = IOP(domain=iop.domain, fiat_shamir=True, zero_knowledge=scheme)
    twin.protocols = dict(iop.protocols)
    twin.prover.witnesses = dict(iop.prover.witnesses)
    return twin


class _MaskedRuns:
    """The runs one test made, each to be repeated with masked messages.

    `patch` makes `IOP.run`, `IOP.prove` and `IOP.verify` record what they
    were called with and returned. `repeat` then makes each recorded run
    again, masked, and returns what went wrong, one line per run.
    """

    def __init__(self) -> None:
        self.runs: list[tuple[IOP, IOP, Statement, Statement, bool]] = []
        self.proofs: dict[int, tuple[Proof, IOP, Statement]] = {}
        self.repeating = False

    def patch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run, prove, verify = IOP.run, IOP.prove, IOP.verify

        def recorded_run(iop: IOP, statement: Statement) -> bool:
            verdict = run(iop, statement)
            if not self.repeating:
                self.runs.append((iop, iop, statement, statement, verdict))
            return verdict

        def recorded_prove(iop: IOP, statement: Statement) -> Proof:
            proof = prove(iop, statement)
            if not self.repeating:
                self.proofs[id(proof)] = (proof, iop, statement)
            return proof

        def recorded_verify(iop: IOP, statement: Statement, proof: Proof) -> bool:
            verdict = verify(iop, statement, proof)
            made = self.proofs.get(id(proof))
            if not self.repeating and made is not None:
                # A proof the test built by hand has no masked counterpart.
                self.runs.append((made[1], iop, made[2], statement, verdict))
            return verdict

        monkeypatch.setattr(IOP, "run", recorded_run)
        monkeypatch.setattr(IOP, "prove", recorded_prove)
        monkeypatch.setattr(IOP, "verify", recorded_verify)

    def repeat(self) -> list[str]:
        self.repeating = True
        problems = []
        for prover_iop, verifier_iop, proved, verified, verdict in self.runs:
            if not (_plain(prover_iop) and _plain(verifier_iop)):
                _masked_outcomes["skipped"] += 1
                continue
            scheme = IdealPadCommitment()
            try:
                try:
                    proof = _masked_twin(prover_iop, scheme).prove(proved)
                    masked: Any = _masked_twin(verifier_iop, scheme).verify(
                        verified, proof
                    )
                except Rejection:
                    # The verifier's code rejects on public data alone.
                    masked = False
            except NotImplementedError:
                _masked_outcomes["not compiled"] += 1
                continue
            except Exception as error:  # noqa: BLE001 - whatever it is, the test fails with it
                _masked_outcomes["failed"] += 1
                problems.append(f"the masked run raised {error!r}")
                continue
            if masked == verdict:
                _masked_outcomes["agree"] += 1
            else:
                _masked_outcomes["failed"] += 1
                problems.append(f"verdict {verdict} in the clear, {masked} masked")
        return problems


@pytest.fixture(autouse=True)
def _masked_runs(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Repeat the test's runs with masked messages when `MASKED_RUNS` is
    set, after its body, and fail the test if one disagrees."""
    if not MASKED_RUNS:
        yield
        return
    runs = _MaskedRuns()
    runs.patch(monkeypatch)
    yield
    problems = runs.repeat()
    if problems:
        pytest.fail("masked runs: " + "; ".join(problems))


def pytest_terminal_summary(terminalreporter: Any) -> None:
    """Print how the masked repetitions of this process ended."""
    if _masked_outcomes:
        counts = ", ".join(f"{n} {kind}" for kind, n in _masked_outcomes.most_common())
        terminalreporter.write_line(f"masked runs: {counts}")


def _bump_first_entry(value, one):
    """Return `value`, a table message, with `one` added to its first entry:
    a changed copy of a `FieldVector`, or a new tuple."""
    if isinstance(value, FieldVector):
        out = value.copy()
        out[0] = out[0] + one
        return out
    return (value[0] + one, *value[1:])


@pytest.fixture
def bump_first_entry() -> Callable:
    """The tamper that adds `one` to the first entry of a table message:
    ``bump_first_entry(value, one)``."""
    return _bump_first_entry
