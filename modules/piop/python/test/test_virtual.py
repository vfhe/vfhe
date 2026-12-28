# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Defined oracles: virtual oracles in a sumcheck and their free reduction
(VirtualEval), the oracle kinds, and Fiat-Shamir over statements carrying
them. Sum definitions and the Composer are in test_composition.py."""

import random

import pytest
from vfhe.arith import (
    MLE,
    ExtensionField,
    Field,
    FieldElement,
    MLE_Variable,
    Ring,
    SparseMLE,
)
from vfhe.piop import (
    IOP,
    ClosedFormOracle,
    CommittedOracle,
    EqOracle,
    ImplicitOracle,
    OracleKind,
    Protocol,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
    VirtualOracle,
    element_digest,
)
from vfhe.piop.protocols import Sumcheck, VirtualEval
from vfhe.piop.protocols.sumcheck import prover_view as view_module
from vfhe.piop.protocols.sumcheck import rounds as rounds_module
from vfhe.piop.relations import Relation_Sum, Relation_Zero
from vfhe.piop.virtual import (
    expand_table,
    gather_bits,
    resolve_table,
    restrict_boolean,
)


class _IntDomain:
    """Deterministic integer challenges (any nonzero integer is exceptional
    for exact integer arithmetic)."""

    def __init__(self, seed=0):
        self._rng = random.Random(seed)

    def random_exceptional(self):
        return self._rng.randrange(2, 1 << 20)


def _vars(*names):
    return [MLE_Variable(n) for n in names]


def _iop(domain=None, **kw):
    iop = IOP(domain=domain or _IntDomain(), **kw)
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


def test_oracle_kinds():
    x = _vars("x0")
    table = MLE(variables=x, evaluations=[1, 2])
    f = TableOracle(table)
    assert f.kind is OracleKind.plain and not f.public
    assert f.polynomial is table and f.variables == x and f.num_vars == 1
    assert f.query({x[0]: 3}) == 1 + 3 * (2 - 1)
    public = TableOracle(MLE(variables=x, evaluations=[1, 2]), public=True)
    assert public.kind is OracleKind.public and public.public
    assert (
        CommittedOracle(x, commitment=object(), scheme=object()).kind
        is OracleKind.committed
    )
    assert VirtualOracle.product([f]).kind is OracleKind.virtual
    assert ImplicitOracle(x).kind is OracleKind.implicit
    v = _vars("y0", "y1", "y2")
    sparse = TableOracle(SparseMLE(variables=v, evaluations={5: 3}), public=True)
    assert sparse.kind is OracleKind.public
    # An oracle wraps an arith table, never another oracle or a bare value;
    # a virtual oracle is defined over oracles, not tables.
    with pytest.raises(TypeError):
        TableOracle(f)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError):
        TableOracle(3)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="TableOracle"):
        VirtualOracle.product([table])


def test_sparse_mle_digest_is_canonical():
    """A sparse table's digest depends on its entries, not on their insertion
    order — the framework keys parked claims on it."""
    v = _vars("x0", "x1", "x2")
    s = SparseMLE(variables=v, evaluations={5: 3, 2: 1})
    same = SparseMLE(variables=v, evaluations={2: 1, 5: 3})
    assert element_digest(s) == element_digest(same)
    assert element_digest(s) != element_digest(
        SparseMLE(variables=v, evaluations={2: 1})
    )


def test_virtual_products_form_sumcheck():
    # G(x0, x1) = f(x0, x1) * g(x0, x1) + 3 * h(x1): degree 2, a term over
    # a subset of the variables. The sumcheck runs on the products form and
    # ends in an Eval claim on G that VirtualEval opens into claims on f,
    # g and h, decided by the verifier in the ideal model.
    x = _vars("x0", "x1")
    x1 = x[1]
    f = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    g = TableOracle(MLE(variables=x, evaluations=[5, 6, 7, 8]))
    h = TableOracle(MLE(variables=[x1], evaluations=[9, 10]))
    G = VirtualOracle(x, [f, g, h], terms=[(1, (0, 1)), (3, (2,))])
    assert G.degree == 2
    total = 1 * 5 + 2 * 6 + 3 * 7 + 4 * 8 + 3 * (9 + 9 + 10 + 10)
    stmt = Statement(Relation_Sum(), oracles=[G], value=total)
    assert stmt.check()
    iop = _iop()
    assert iop.run(stmt)
    assert iop.transcript.order[:2] == ["sumcheck/g0", "sumcheck/r0"]
    assert len(iop.transcript.entries["sumcheck/g0"].result()) == 3  # degree 2
    assert "virtual/0/vals" in iop.transcript.order
    assert not _iop().run(Statement(Relation_Sum(), oracles=[G], value=total + 1))


class _ReadsTheWitness(VirtualEval):
    """`VirtualEval`, recording what the prover holds as the claim's witness
    when the claim reaches it."""

    def __init__(self, seen):
        self.seen = seen

    async def prove(self, prover, statements):
        (statement,) = statements
        self.seen.append((statement, dict(prover.witnesses.get(statement, {}))))
        return await super().prove(prover, statements)


@pytest.mark.parametrize("with_eq", [False, True], ids=["dense", "eq-factored"])
def test_sumcheck_leaves_the_constituent_values_as_the_claims_witness(with_eq):
    """After its last round the sumcheck prover's tables are the
    constituents at the point r; they become the witness of the evaluation
    claim on the virtual oracle, keyed by constituent index, and
    `VirtualEval` sends them instead of evaluating the constituents again.
    Covered: an oracle under two maps, each fixing a variable, and the eq~
    factor, whose value the eq-factored view does not hold (the verifier
    evaluates it)."""
    from vfhe.arith import FieldVector, PseudoMersenneField

    field = PseudoMersenneField.generate(127, two_adicity=4)
    rng = random.Random(3)
    x = _vars("x0", "x1", "x2")
    w = _vars("w0", "w1", "w2", "w3")

    def table(variables):
        values = [field(rng.randrange(1 << 30)) for _ in range(1 << len(variables))]
        return MLE(
            field=field, variables=variables, evaluations=FieldVector(field, values)
        )

    f = TableOracle(table(x))
    W = TableOracle(table(w))
    low = {w[0]: x[0], w[1]: x[1], w[2]: x[2], w[3]: field.zero}
    high = {w[0]: x[0], w[1]: x[1], w[2]: x[2], w[3]: field.one}
    eq = EqOracle(field, [field(rng.randrange(1 << 30)) for _ in x], variables=x)
    constituents = [f, W, W]
    maps = [{v: v for v in x}, low, high]
    terms = [(field.one, (0, 1)), (field(5), (1, 2))]
    if with_eq:
        constituents = [eq, *constituents]
        maps = [{v: v for v in x}, *maps]
        terms = [(c, (0, *(i + 1 for i in idxs))) for c, idxs in terms]
    G = VirtualOracle(x, constituents, terms=terms, maps=maps)
    total = None
    for b in range(8):
        point = {v: field((b >> i) & 1) for i, v in enumerate(x)}
        e = G.query(point)
        total = e if total is None else total + e
    stmt = Statement(Relation_Sum(), oracles=[G], value=total)

    seen = []
    iop = IOP(domain=field)
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_Eval, _ReadsTheWitness(seen), kind=OracleKind.virtual)
    assert iop.run(stmt)
    ((claim, values),) = seen
    point = dict(claim.point)
    expected = {
        j: resolve_table(c).evaluate(G.query_point(j, point), in_place=False).constant()
        for j, c in enumerate(G.constituents)
        if not isinstance(c, EqOracle)
    }
    assert values == expected
    assert claim not in iop.prover.witnesses  # taken by VirtualEval
    sent = iop.transcript.entries[f"virtual{claim.path}/vals"].result()
    assert list(sent) == [expected[idxs[0]] for _, _, idxs in G.claims(point)]


def test_virtual_same_oracle_under_two_maps():
    # G(x, y) = W(x) * W(y): one oracle, two constituents, two renamings;
    # sum over the cube is (sum W)^2, and the reduction ends in two claims
    # on W at two points.
    w = _vars("w0", "w1")
    xs, ys = _vars("x0", "x1"), _vars("y0", "y1")
    W = TableOracle(MLE(variables=w, evaluations=[1, 2, 3, 4]))
    maps = [dict(zip(w, xs, strict=True)), dict(zip(w, ys, strict=True))]
    G = VirtualOracle(xs + ys, [W, W], terms=[(1, (0, 1))], maps=maps)
    stmt = Statement(Relation_Sum(), oracles=[G], value=100)
    assert stmt.check()
    terminal = []

    class _Record(Protocol):
        reduces_from = Relation_Eval

        async def prove(self, prover, statements):
            return []

        async def verify(self, verifier, statements):
            terminal.extend(statements)
            return []

    iop = _iop()
    iop.register(Relation_Eval, _Record())  # plain oracles
    assert iop.run(stmt)
    assert len(terminal) == 2 and all(s.oracles[0] is W for s in terminal)
    assert terminal[0].point != terminal[1].point
    assert all(s.check() for s in terminal)


def test_individual_degrees_are_the_degree_in_every_variable():
    # h reads x1 only, W is read once through x and once at a constant, and
    # the last term repeats a constituent.
    x0, x1 = x = _vars("x0", "x1")
    w = _vars("w0", "w1")
    f = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    h = TableOracle(MLE(variables=[x1], evaluations=[9, 10]))
    W = TableOracle(MLE(variables=w, evaluations=[1, 2, 3, 4]))
    maps = [
        {v: v for v in x},
        {x1: x1},
        dict(zip(w, x, strict=True)),
        {w[0]: x0, w[1]: 1},
    ]
    G = VirtualOracle(
        x, [f, h, W, W], terms=[(1, (0, 1, 2)), (2, (3,)), (1, (1, 1))], maps=maps
    )
    assert G.individual_degrees() == [G.degree_in(v) for v in x] == [2, 3]
    # A constituent that reads one variable through two of its own counts
    # once, as in `degree_in`.
    twice = VirtualOracle(x, [W], terms=[(1, (0,))], maps=[{w[0]: x0, w[1]: x0}])
    assert twice.individual_degrees() == [twice.degree_in(v) for v in x] == [1, 0]
    assert VirtualOracle([], [], terms=[]).individual_degrees() == []


def test_virtual_claims_dedupe_and_skip_public():
    x = _vars("x0", "x1")
    W = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    E = TableOracle(MLE(variables=x, evaluations=[1, 0, 0, 1]), public=True)
    # G = E * W + W: three constituents, one public, W twice at the same point.
    G = VirtualOracle(x, [E, W, W], terms=[(1, (0, 1)), (1, (2,))])
    claims = G.claims({x[0]: 5, x[1]: 7})
    assert len(claims) == 1
    c, pt, idxs = claims[0]
    assert c is W and pt == {x[0]: 5, x[1]: 7} and idxs == [1, 2]
    assert not G.public
    assert VirtualOracle.product([E]).public
    # Symbolic binding: constituents untouched, sources become constants.
    H = G.evaluate({x[0]: 5})
    assert H.variables == [x[1]] and G.variables == x
    assert H.maps[1][x[0]] == 5 and H.constituents[1] is W


def test_parking_rule_waits_for_all_claims_on_an_oracle():
    # Zero -> an Eval claim on f and a Sum claim on f (synthetic), the Eval
    # first in the worklist. The Eval must wait for the Sum to be reduced to
    # its own Eval, so the bundle protocol for plain oracles sees both at
    # once: without parking it would see [1, 1] per party.
    sizes = []

    class _Split(Protocol):
        reduces_from = Relation_Zero
        reduces_to = (Relation_Eval, Relation_Sum)

        async def prove(self, prover, statements):
            return self._go(statements)

        async def verify(self, verifier, statements):
            return self._go(statements)

        def _go(self, statements):
            (s,) = statements
            (f,) = s.oracles
            (x0, x1) = f.variables
            return [
                self.reduce(statements, Relation_Eval, point={x0: 1, x1: 1}, value=4),
                self.reduce(statements, Relation_Sum, value=sum(f.polynomial.table)),
            ]

    class _Bundle(Protocol):
        reduces_from = Relation_Eval
        batching = True

        async def prove(self, prover, statements):
            sizes.append(len(statements))
            return []

        async def verify(self, verifier, statements):
            sizes.append(len(statements))
            assert all(s.check() for s in statements)
            return []

    x = _vars("x0", "x1")
    f = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    iop = _iop()
    iop.register(Relation_Zero, _Split())
    iop.register(Relation_Eval, _Bundle())
    assert iop.run(Statement(Relation_Zero(), oracles=[f]))
    assert sizes == [2, 2]


@pytest.mark.parametrize(
    ("grouped", "expected"), [(True, [2, 2]), (False, [1, 1, 1, 1])]
)
def test_bundle_key_groups_claims_on_several_oracles(grouped, expected):
    # Zero on (f, g) -> an Eval claim on f and a Sum claim on g, the Eval
    # first. A bundle protocol whose `bundle_key` maps f and g to one key
    # gets both Eval claims in one bundle: the claim on f is parked until
    # the Sum has produced the claim on g. With the default key (the oracle)
    # nothing waits, and each claim is a bundle of its own.
    sizes = []
    x = _vars("x0", "x1")
    f = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    g = TableOracle(MLE(variables=x, evaluations=[5, 6, 7, 8]))

    class _Split(Protocol):
        reduces_from = Relation_Zero
        reduces_to = (Relation_Eval, Relation_Sum)

        async def prove(self, prover, statements):
            return self._go(statements)

        async def verify(self, verifier, statements):
            return self._go(statements)

        def _go(self, statements):
            return [
                self.reduce(
                    statements,
                    Relation_Eval,
                    oracles=[f],
                    point={x[0]: 1, x[1]: 1},
                    value=4,
                ),
                self.reduce(statements, Relation_Sum, oracles=[g], value=26),
            ]

    class _Bundle(Protocol):
        reduces_from = Relation_Eval
        batching = True

        def bundle_key(self, oracle):
            if grouped and (oracle is f or oracle is g):
                return "f and g"
            return super().bundle_key(oracle)

        async def prove(self, prover, statements):
            sizes.append(len(statements))
            return []

        async def verify(self, verifier, statements):
            sizes.append(len(statements))
            assert all(s.check() for s in statements)
            return []

    iop = _iop()
    iop.register(Relation_Zero, _Split())
    iop.register(Relation_Eval, _Bundle())
    assert iop.run(Statement(Relation_Zero(), oracles=[f, g]))
    assert sizes == expected


def test_parking_rule_sees_an_oracle_read_through_the_index():
    # As above, but the second frontier statement mentions f only through
    # its relation's index: a statement of `_Reads(index={"table": f})` with
    # no instance oracle, whose protocol emits a claim on that table. The
    # Eval on f must wait for it, or the bundle sees [1, 1] per party.
    sizes = []

    class _Reads(Relation):
        name = "reads"
        fields = ()
        index_fields = ("table",)

    class _Split(Protocol):
        reduces_from = Relation_Zero
        reduces_to = (Relation_Eval, _Reads)

        async def prove(self, prover, statements):
            return self._go(statements)

        async def verify(self, verifier, statements):
            return self._go(statements)

        def _go(self, statements):
            (s,) = statements
            (f,) = s.oracles
            (x0, x1) = f.variables
            return [
                self.reduce(statements, Relation_Eval, point={x0: 1, x1: 1}, value=4),
                self.reduce(statements, _Reads(index={"table": f})),
            ]

    class _Open(Protocol):
        reduces_from = _Reads
        reduces_to = (Relation_Eval,)

        async def prove(self, prover, statements):
            return self._go(statements)

        async def verify(self, verifier, statements):
            return self._go(statements)

        def _go(self, statements):
            (s,) = statements
            f = s.index["table"]
            (x0, x1) = f.variables
            return [
                self.reduce(
                    statements,
                    oracles=[f],
                    point={x0: 0, x1: 0},
                    value=f.polynomial.table[0],
                )
            ]

    class _Bundle(Protocol):
        reduces_from = Relation_Eval
        batching = True

        async def prove(self, prover, statements):
            sizes.append(len(statements))
            return []

        async def verify(self, verifier, statements):
            sizes.append(len(statements))
            assert all(s.check() for s in statements)
            return []

    x = _vars("x0", "x1")
    f = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    iop = _iop()
    iop.register(Relation_Zero, _Split())
    iop.register(_Reads, _Open())
    iop.register(Relation_Eval, _Bundle())
    assert iop.run(Statement(Relation_Zero(), oracles=[f]))
    assert sizes == [2, 2]


def _scanning_next(party, worklist):
    """The parking rule as a scan of the whole worklist per candidate, the
    reference the driver's index must agree with."""
    from vfhe.piop.oracle import oracle_closure
    from vfhe.piop.relation import statement_oracles

    for stmt in worklist:
        subject = stmt.relation.subject(stmt)
        protocol = None if subject is None else party.iop.protocol_for(stmt)
        parked = False
        if protocol is not None and protocol.batching:
            key = party._bundle_key(stmt)
            subject_key = protocol.bundle_key(subject)
            parked = any(
                other is not stmt
                and party._bundle_key(other) != key
                and any(
                    protocol.bundle_key(o) == subject_key
                    for o in oracle_closure(statement_oracles(other))
                )
                for other in worklist
            )
        if not parked:
            return stmt
    raise AssertionError("the reference parked everything")


def test_the_parking_index_picks_what_the_scan_picks(monkeypatch):
    """Many oracles, each with an Eval claim that must wait for a Sum claim
    on it: every statement the driver picks is the one a scan of the
    worklist would pick, and the protocols' bundle keys are computed a
    number of times linear in the claims, not quadratic."""
    from vfhe.piop.party import Party

    oracles = 24
    sizes, key_calls = [], [0]

    class _Split(Protocol):
        reduces_from = Relation_Zero
        reduces_to = (Relation_Eval, Relation_Sum)

        async def prove(self, prover, statements):
            return self._go(statements)

        async def verify(self, verifier, statements):
            return self._go(statements)

        def _go(self, statements):
            (s,) = statements
            evals = [
                self.reduce(
                    statements,
                    Relation_Eval,
                    oracles=[f],
                    point=dict(zip(f.variables, (1, 1), strict=True)),
                    value=f.polynomial.table[3],
                )
                for f in s.oracles
            ]
            sums = [
                self.reduce(
                    statements, Relation_Sum, oracles=[f], value=sum(f.polynomial.table)
                )
                for f in s.oracles
            ]
            return evals + sums

    class _Bundle(Protocol):
        reduces_from = Relation_Eval
        batching = True

        def bundle_key(self, oracle):
            key_calls[0] += 1
            return id(oracle)

        async def prove(self, prover, statements):
            sizes.append(len(statements))
            return []

        async def verify(self, verifier, statements):
            sizes.append(len(statements))
            return []

    original = Party._next

    def checked(self, worklist):
        chosen = original(self, worklist)
        assert chosen is _scanning_next(self, list(worklist))
        return chosen

    fs = [
        TableOracle(MLE(variables=_vars("x0", "x1"), evaluations=[1, 2, 3, i]))
        for i in range(oracles)
    ]
    iop = _iop()
    iop.register(Relation_Zero, _Split())
    iop.register(Relation_Eval, _Bundle())
    monkeypatch.setattr(Party, "_next", checked)
    assert iop.run(Statement(Relation_Zero(), oracles=fs))
    assert sizes == [2] * (2 * oracles)

    monkeypatch.setattr(Party, "_next", original)
    key_calls[0] = 0
    iop = _iop()
    iop.register(Relation_Zero, _Split())
    iop.register(Relation_Eval, _Bundle())
    assert iop.run(Statement(Relation_Zero(), oracles=fs))
    # A scan costs about (2 * oracles)^2 per party; the index a few per claim.
    assert key_calls[0] < 40 * oracles


def test_public_eval_is_terminal_even_with_a_default_protocol():
    calls = []

    class _Never(Protocol):
        batching = True

        async def prove(self, prover, statements):
            calls.append("prove")
            return []

        async def verify(self, verifier, statements):
            calls.append("verify")
            return []

    x = _vars("x0")
    e = TableOracle(MLE(variables=x, evaluations=[3, 4]), public=True)
    iop = _iop()
    iop.register(Relation_Eval, _Never())
    assert iop.run(Statement(Relation_Eval(), oracles=[e], point={x[0]: 2}, value=5))
    assert calls == []


def test_fiat_shamir_over_defined_oracles():
    ring = Ring(1024, prime_size=[49], split_degree=4)
    w = _vars("w0", "w1")
    W = TableOracle(MLE(ring=ring, variables=w, evaluations=[2, 3, 5, 7]))
    E = TableOracle(MLE(ring=ring, variables=w, evaluations=[1, 0, 0, 1]), public=True)
    G = VirtualOracle(w, [E, W, W], terms=[(1, (0, 1)), (1, (2,))])  # E W + W
    # The sumcheck's challenges come from the chain; VirtualEval ends it.
    total = (2 + 7) + (2 + 3 + 5 + 7)
    stmt = Statement(Relation_Sum(), oracles=[G], value=total)
    proofs = []
    for _ in range(2):
        iop = _iop(domain=ring, fiat_shamir=True)
        proofs.append(iop.prove(stmt))
    assert proofs[0].labels == proofs[1].labels
    assert proofs[0].digest() == proofs[1].digest()
    assert _iop(domain=ring, fiat_shamir=True).verify(stmt, proofs[0])
    assert any(label.startswith("sumcheck") for label in proofs[0].labels)
    bad = Statement(Relation_Sum(), oracles=[G], value=total + 1)
    assert not _iop(domain=ring, fiat_shamir=True).verify(bad, proofs[0])


def test_dense_view_three_ring_factors_take_the_native_round(monkeypatch):
    # A products form with a three-factor term over ring tables: the dense
    # prover view sends that term's node sums through the three-factor
    # kernel, every variable position, with the pure-Python sums' values.
    ring = Ring(1024, prime_size=[49], split_degree=4)
    x = _vars("x0", "x1", "x2")
    f, g, h = (
        TableOracle(
            MLE(
                ring=ring,
                variables=x,
                evaluations=[ring.random_element() for _ in range(8)],
            )
        )
        for _ in range(3)
    )
    G = VirtualOracle(x, [f, g, h], terms=[(1, (0, 1, 2)), (5, (0, 1))])

    def messages():
        view = view_module.prover_view(G, {}, strategy="dense")
        return [view.round_evals(var) for var in x]

    calls = []
    native_kernel = view_module.prod3_round_evals_native

    def counted(*args):
        calls.append(args[-1])
        return native_kernel(*args)

    monkeypatch.setattr(view_module, "prod3_round_evals_native", counted)
    native = messages()
    assert calls == x
    monkeypatch.setattr(
        view_module,
        "prod3_round_evals_native",
        lambda a, b, c, var: rounds_module._prod_round_evals_python([a, b, c], var),
    )
    python = messages()
    for a, b in zip(native, python, strict=True):
        assert len(a) == 4
        assert all(u == w for u, w in zip(a, b, strict=True))


@pytest.mark.parametrize("domain", ["ring", "field"])
def test_dense_view_shares_its_constituents_entries(domain):
    # A constituent read through a renaming is not copied: the view's table
    # holds the witness's entries. Binding the view in place, as the round
    # loop does, leaves the witness's table as it was.
    if domain == "ring":
        ring = Ring(64, prime_size=[49], split_degree=4)
        entries = [ring.random_element() for _ in range(8)]
        table = MLE(ring=ring, variables=_vars("a0", "a1", "a2"), evaluations=entries)
        r = ring.random_exceptional()
    else:
        field = ExtensionField((1 << 61) - 31, 4, 7)
        entries = [FieldElement(field, [i, i + 1, 0, 0]) for i in range(8)]
        table = MLE(field=field, variables=_vars("a0", "a1", "a2"), evaluations=entries)
        r = FieldElement(field, [3, 1, 4, 1])
    before = table.copy()
    x = _vars("x0", "x1", "x2")
    W = TableOracle(table)
    renaming = dict(zip(W.variables, x, strict=True))
    G = VirtualOracle(x, [W, W], [(1, (0, 1))], maps=[renaming, renaming])
    view = view_module.prover_view(G, {}, strategy="dense")
    for t in view.tables:
        assert t.table is table.table or all(
            a is b for a, b in zip(t.table, table.table, strict=True)
        )
    point = [r, 2, 5]
    value = before.evaluate(point, in_place=False).constant()
    for var, coordinate in zip(x, point, strict=True):
        view = view.evaluate({var: coordinate})
    assert view.constant() == value * value
    assert table.variables == before.variables
    assert all(a == b for a, b in zip(table.table, before.table, strict=True))


def test_dense_view_any_product_takes_the_native_round(monkeypatch):
    # A degree-4 products form with terms of one to four ring tables, one of
    # them with a table repeated: at five nodes no fixed-degree kernel
    # applies, every term goes to the kernel for any product, and the
    # Fiat-Shamir proof is the one the Python node sums give.
    ring = Ring(1024, prime_size=[49, 49], split_degree=4)
    x = _vars("x0", "x1", "x2", "x3")
    tables = [
        MLE(
            ring=ring,
            variables=x,
            evaluations=[ring.random_element() for _ in range(16)],
        )
        for _ in range(4)
    ]
    terms = [
        (1, (0, 1, 2, 3)),
        (3, (0, 1, 2)),
        (5, (1, 3)),
        (7, (2,)),
        (2, (0, 0, 1)),
    ]
    G = VirtualOracle(x, [TableOracle(t) for t in tables], terms=terms)
    total = None
    for b in range(16):
        for coeff, idxs in terms:
            product = tables[idxs[0]].table[b]
            for j in idxs[1:]:
                product = product * tables[j].table[b]
            product = product * coeff
            total = product if total is None else total + product
    stmt = Statement(Relation_Sum(), oracles=[G], value=total)

    calls = []
    kernel = view_module.prod_round_evals_native

    def counted(tables, nodes, var):
        calls.append((len(tables), nodes))
        return kernel(tables, nodes, var)

    monkeypatch.setattr(view_module, "prod_round_evals_native", counted)
    native = _iop(domain=ring, fiat_shamir=True).prove(stmt)
    assert sorted(set(calls)) == [(1, 5), (2, 5), (3, 5), (4, 5)]
    monkeypatch.setattr(
        view_module,
        "prod_round_evals_native",
        lambda tables, nodes, var: view_module._term_round_evals_python(
            tables, tables[0].variables.index(var), nodes
        ),
    )
    python = _iop(domain=ring, fiat_shamir=True).prove(stmt)
    monkeypatch.undo()
    assert native.labels == python.labels
    assert native.digest() == python.digest()
    assert _iop(domain=ring, fiat_shamir=True).verify(stmt, native)


def _index_oracle(ring, x, identity=b"index-weights"):
    """P(x) = sum_i 2^i x_i, the MLE of b -> the integer b, as a closed-form
    oracle, with a record of every table build."""
    built = []

    def table():
        built.append(True)
        return MLE(ring=ring, variables=x, evaluations=list(range(1 << len(x))))

    def evaluate(coordinates):
        terms = [c * (1 << i) for i, c in enumerate(coordinates)]
        return sum(terms[1:], terms[0])

    return ClosedFormOracle(x, evaluate, table, identity), built


def test_closed_form_oracle_decides_as_the_table_oracle():
    # sum_b P(b) f(b) with P in closed form: a Fiat-Shamir sumcheck accepts
    # the true sum and rejects a false one exactly as with P as a public
    # table; the verifier never builds P's table, the prover does.
    ring = Ring(1024, prime_size=[49], split_degree=4)
    x = _vars("x0", "x1", "x2")
    f = TableOracle(MLE(ring=ring, variables=x, evaluations=[3, 1, 4, 1, 5, 9, 2, 6]))
    total = sum(i * e for i, e in enumerate([3, 1, 4, 1, 5, 9, 2, 6]))
    table = TableOracle(
        MLE(ring=ring, variables=x, evaluations=list(range(8))), public=True
    )
    closed, built = _index_oracle(ring, x)
    assert closed.kind is OracleKind.public and closed.public
    point = {x[0]: 7, x[1]: 11, x[2]: 13}
    assert closed.query(point) == table.query(point)
    assert built == []

    def decide(prover_public, verifier_public, value):
        def statement(public):
            G = VirtualOracle.product([public, f])
            return Statement(Relation_Sum(), oracles=[G], value=value)

        proof = _iop(domain=ring, fiat_shamir=True).prove(statement(prover_public))
        return _iop(domain=ring, fiat_shamir=True).verify(
            statement(verifier_public), proof
        )

    for value in (total, total + 1):
        on_prover, built_by_prover = _index_oracle(ring, x)
        on_verifier, built_by_verifier = _index_oracle(ring, x)
        accepted = decide(on_prover, on_verifier, value)
        assert accepted == decide(table, table, value) == (value == total)
        assert built_by_prover == [True] and built_by_verifier == []


def test_closed_form_oracle_digest_binds_identity_and_variables():
    ring = Ring(1024, prime_size=[49], split_degree=4)
    x = _vars("x0", "x1")
    a, _ = _index_oracle(ring, x)
    b, _ = _index_oracle(ring, x)
    c, _ = _index_oracle(ring, x, identity=b"index-weights/2")
    d, _ = _index_oracle(ring, _vars("y0", "y1"))
    assert a.digest() == b.digest()
    assert len({a.digest(), c.digest(), d.digest()}) == 3
    with pytest.raises(TypeError):
        _index_oracle(ring, x, identity=b"")
    with pytest.raises(TypeError):
        _index_oracle(ring, x, identity="index-weights")  # pyright: ignore[reportArgumentType]
    wrong = ClosedFormOracle(
        x,
        lambda _coordinates: 0,
        lambda: MLE(ring=ring, variables=x[::-1], evaluations=[0] * 4),
        b"w",
    )
    with pytest.raises(ValueError, match="variables"):
        _ = wrong.polynomial


# --- restrictions ------------------------------------------------------------


def test_sparse_restrict_is_the_dense_slice():
    rng = random.Random(11)
    v = _vars("t", "x0", "x1", "x2")
    entries = {k: rng.randrange(1, 9) for k in rng.sample(range(16), 7)}
    s = SparseMLE(variables=v, evaluations=entries)
    dense = s.materialize()
    for fixed in ({v[0]: 1}, {v[0]: 0, v[2]: 1}, {v[3]: 0}, {}):
        sliced = s.restrict(fixed)
        assert sliced.variables == [u for u in v if u not in fixed]
        expected = dense.evaluate(fixed, in_place=False)
        assert list(sliced.materialize().table) == list(expected.table)
    # The whole table fixed: one entry, or none.
    k = next(iter(entries))
    point = {u: (k >> i) & 1 for i, u in enumerate(v)}
    assert s.restrict(point).evaluations == {0: entries[k]}
    # A slice, not a partial evaluation; and only this table's variables.
    with pytest.raises(ValueError, match="0 or 1"):
        s.restrict({v[0]: 2})
    with pytest.raises(ValueError, match="not a variable"):
        s.restrict({_vars("w")[0]: 0})


def test_restriction_form_and_resolution():
    t, x = _vars("t"), _vars("x0", "x1")
    r = _vars("r0", "r1")
    sparse = SparseMLE(variables=t + x, evaluations={0: 5, 3: 7, 6: 11})  # (t, x0, x1)
    P = TableOracle(sparse)
    r0 = VirtualOracle.restriction(P, r, {t[0]: 0})
    r1 = VirtualOracle.restriction(P, r, {t[0]: 1})
    assert (
        r0.is_restriction()
        and r0.variables == r
        and r0.maps[0]
        == {
            t[0]: 0,
            x[0]: r[0],
            x[1]: r[1],
        }
    )
    assert r0.kind is OracleKind.virtual and not r0.public
    # Resolved: the slice at t, renamed to the restriction's variables.
    s0, s1 = resolve_table(r0), resolve_table(r1)
    assert isinstance(s0, SparseMLE) and s0.variables == r
    assert s0.evaluations == {0: 5, 3: 11} and s1.evaluations == {1: 7}
    # Through a witness: an implicit master whose stored table is sparse.
    h = ImplicitOracle(t + x)
    assert resolve_table(
        VirtualOracle.restriction(h, r, {t[0]: 1}), {h: sparse}
    ).evaluations == {1: 7}
    # A dense constituent: the partial evaluation, renamed.
    D = TableOracle(MLE(variables=t + x, evaluations=list(range(8))))
    d1 = resolve_table(VirtualOracle.restriction(D, r, {t[0]: 1}))
    assert isinstance(d1, MLE) and d1.variables == r
    assert list(d1.table) == [1, 3, 5, 7]
    # No fixed coordinate: a renaming.
    rn = resolve_table(VirtualOracle.restriction(D, t + r, {}))
    assert rn.variables == t + r and list(rn.table) == list(range(8))
    # A product has no table.
    with pytest.raises(TypeError, match="restriction"):
        resolve_table(VirtualOracle.product([P, D]))
    # Not restrictions, but partial evaluations: a scaled term resolves to
    # the scaled slice, a slice at a non-bit to the partial evaluation of
    # the materialized table.
    scaled = VirtualOracle(r, [P], [(2, (0,))], [r0.maps[0]])
    assert not scaled.is_restriction() and scaled.is_partial_evaluation()
    s2 = resolve_table(scaled)
    assert s2.variables == r and s2.evaluations == {0: 10, 3: 22}
    at3 = r0.evaluate({r[0]: 3})
    assert not at3.is_restriction() and at3.is_partial_evaluation()
    d3 = resolve_table(at3)
    assert isinstance(d3, MLE) and d3.variables == [r[1]]
    # The slice t = 0 is (5, 0, 0, 11) over (x0, x1); at x0 = 3 it is
    # 5 + 3 * (0 - 5) and 0 + 3 * (11 - 0) over x1.
    expected = sparse.materialize().evaluate({t[0]: 0, x[0]: 3}, in_place=False)
    assert list(d3.table) == list(expected.table) == [-10, 33]
    with pytest.raises(ValueError):
        VirtualOracle.restriction(P, r, {t[0]: 2})
    with pytest.raises(ValueError):  # too few names for the free variables
        VirtualOracle.restriction(P, r[:1], {t[0]: 1})
    # The sparse table is never materialized by resolve_table.
    assert resolve_table(P) is sparse


def test_partial_evaluation_resolves_reduces_and_folds():
    """`c * p(., alpha)` over an extension field, at non-bit constants: its
    table, its queries, the reduction of a claim on it to one claim on `p`,
    and a sumcheck with it as a factor."""
    field = Field(562949948178433, 2, 5)
    rng = random.Random(23)
    x, z, y = _vars("x0", "x1"), _vars("z0", "z1"), _vars("y0", "y1")
    p = TableOracle(
        MLE(
            field=field,
            variables=x + z,
            evaluations=[field(rng.randrange(field.prime)) for _ in range(16)],
        )
    )
    alpha = [field.random_exceptional() for _ in z]
    c = field.random_exceptional()
    fixed = dict(zip(z, alpha, strict=True))
    h = VirtualOracle.partial_evaluation(p, y, fixed, c)
    assert h.is_partial_evaluation() and not h.is_restriction()
    assert h.variables == y and h.domain is field
    assert h.kind is OracleKind.virtual

    # The table: the partial evaluation of p's table at z = alpha, scaled.
    table = resolve_table(h)
    assert isinstance(table, MLE) and table.variables == y
    expected = p.polynomial.evaluate(fixed, in_place=False)
    assert list(table.table) == [c * e for e in expected.table]

    # A query: one query to p at (point, alpha), scaled.
    point = {v: field.random_exceptional() for v in y}
    at_p = {**dict(zip(x, (point[v] for v in y), strict=True)), **fixed}
    value = h.query(point)
    assert value == c * p.query(at_p)

    # VirtualEval: a claim on h becomes one claim on p, at (point, alpha),
    # with the value the claim's divided by c.
    terminal = []

    class _Record(Protocol):
        reduces_from = Relation_Eval

        async def prove(self, prover, statements):
            return []

        async def verify(self, verifier, statements):
            terminal.extend(statements)
            return []

    def eval_iop():
        iop = IOP(domain=field)
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        iop.register(Relation_Eval, _Record())  # plain oracles
        return iop

    claim = Statement(Relation_Eval(), oracles=[h], point=point, value=value)
    assert eval_iop().run(claim)
    assert len(terminal) == 1
    (on_p,) = terminal
    assert on_p.oracles[0] is p and dict(on_p.point) == at_p
    assert on_p.check() and c * on_p.value == value
    wrong = Statement(
        Relation_Eval(), oracles=[h], point=point, value=value + field.one
    )
    assert not eval_iop().run(wrong)

    # A factor of a sumcheck: sum_b h(b) g(b), ending in claims that
    # VirtualEval reduces, h's to one on p.
    g = TableOracle(
        MLE(
            field=field,
            variables=y,
            evaluations=[field(rng.randrange(field.prime)) for _ in range(4)],
        )
    )
    G = VirtualOracle.product([h, g])
    products = [a * b for a, b in zip(table.table, g.polynomial.table, strict=True)]
    total = products[0]
    for product in products[1:]:
        total = total + product
    stmt = Statement(Relation_Sum(), oracles=[G], value=total)
    assert stmt.check()
    assert _iop(domain=field).run(stmt)
    bad = Statement(Relation_Sum(), oracles=[G], value=total + field.one)
    assert not _iop(domain=field).run(bad)
    proof = _iop(domain=field, fiat_shamir=True).prove(stmt)
    assert _iop(domain=field, fiat_shamir=True).verify(stmt, proof)
    assert not _iop(domain=field, fiat_shamir=True).verify(bad, proof)

    # Constants only, and one name per free variable.
    with pytest.raises(ValueError, match="constants"):
        VirtualOracle.partial_evaluation(p, y, {z[0]: alpha[0], z[1]: y[0]})
    with pytest.raises(ValueError, match="names"):
        VirtualOracle.partial_evaluation(p, y[:1], fixed, c)


# --- the domain an oracle names -----------------------------------------------


def test_every_oracle_kind_names_its_domain():
    """`Oracle.domain`: the table's ring or field, an eq~ oracle's, a closed
    form's (without building its table), a committed oracle's scheme's, an
    implicit head's when given; None where it is unknown, which leaves the
    IOP's domain."""
    ring = Ring(64, prime_size=[30, 30], split_degree=1)
    other = Ring(32, prime_size=[30], split_degree=1)
    x = [MLE_Variable(f"x{i}") for i in range(2)]
    table = TableOracle(MLE(ring=ring, variables=x, evaluations=[1, 2, 3, 4]))
    plain = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    assert table.domain is ring
    assert plain.domain is None
    assert EqOracle(ring, [1, 0], x).domain is ring

    built = []

    def build():
        built.append(True)
        return MLE(ring=ring, variables=x, evaluations=[0, 0, 0, 0])

    closed = ClosedFormOracle(x, lambda _: 0, build, b"zero", domain=ring)
    assert closed.domain is ring and not built
    assert ClosedFormOracle(x, lambda _: 0, build, b"zero").domain is None

    class _Scheme:
        domain = ring

    assert CommittedOracle(x, object(), _Scheme()).domain is ring
    assert CommittedOracle(x, object(), object()).domain is None
    assert ImplicitOracle(x).domain is None
    assert ImplicitOracle(x, ring).domain is ring

    assert VirtualOracle.product([table, ImplicitOracle(x)]).domain is ring
    assert VirtualOracle.product([plain, ImplicitOracle(x)]).domain is None
    foreign = TableOracle(MLE(ring=other, variables=x, evaluations=[1, 2, 3, 4]))
    with pytest.raises(ValueError, match="different domains"):
        _ = VirtualOracle.product([table, foreign]).domain


def _field_table(field, names, seed=b"table"):
    from vfhe.arith import FieldVector

    vector = FieldVector(field, 1 << len(names))
    vector.sample_random(seed)
    return MLE(field=field, variables=_vars(*names), evaluations=vector)


@pytest.mark.parametrize("domain", ["field", "ring"])
@pytest.mark.parametrize(
    "order", [(2, 0, 1), (None, 0, 1, 2), (0, None, 2, None, 1), (1, 2, None, 0)]
)
def test_expand_table_is_the_entry_by_entry_expansion(domain, order):
    """Entry `idx` of the expansion is the table's entry at the bits of `idx`
    where its variables now sit (`gather_bits`), the added variables
    (`None`) ignored."""
    if domain == "field":
        table = _field_table(ExtensionField((1 << 61) - 1, 2, 3), ["a0", "a1", "a2"])
    else:
        ring = Ring(16, prime_size=[30], split_degree=1)
        table = MLE(
            ring=ring,
            variables=_vars("a0", "a1", "a2"),
            evaluations=[ring.random_element() for _ in range(8)],
        )
    variables = [
        table.variables[k] if k is not None else MLE_Variable(f"new{j}")
        for j, k in enumerate(order)
    ]
    own = [variables.index(v) for v in table.variables]
    expanded = expand_table(table, variables)
    assert expanded.variables == variables
    for idx in range(1 << len(variables)):
        assert expanded.table[idx] == table.table[gather_bits(idx, own)]


@pytest.mark.parametrize("which", ["ints", "elements"])
def test_restrict_boolean_is_the_partial_evaluation_at_bits(which):
    field = ExtensionField((1 << 61) - 31, 4, 7)
    table = _field_table(field, ["a0", "a1", "a2", "a3"])
    a = table.variables
    bit = (
        (lambda b: b) if which == "ints" else (lambda b: field.one if b else field.zero)
    )
    for fixed in (
        {a[1]: bit(1)},
        {a[0]: bit(0), a[3]: bit(1)},
        {a[2]: bit(1), a[0]: bit(1)},
    ):
        restricted = restrict_boolean(table, fixed)
        want = table.evaluate(fixed, in_place=False)
        assert restricted is not None and restricted.variables == want.variables
        assert list(restricted.table) == list(want.table)
    # Not bits, a variable the table lacks, or a ring table: left to the caller.
    assert restrict_boolean(table, {a[0]: 2}) is None
    assert restrict_boolean(table, {a[0]: FieldElement(field, [0, 1, 0, 0])}) is None
    assert restrict_boolean(table, {MLE_Variable("other"): 1}) is None
    ring = Ring(16, prime_size=[30], split_degree=1)
    ring_table = MLE(
        ring=ring, variables=_vars("b0"), evaluations=[ring.random_element()] * 2
    )
    assert restrict_boolean(ring_table, {ring_table.variables[0]: 1}) is None


def test_a_field_restriction_resolves_by_the_gather():
    field = ExtensionField((1 << 61) - 1, 2, 3)
    table = _field_table(field, ["t", "x0", "x1"])
    t, x0, x1 = table.variables
    r = _vars("r0", "r1")
    restriction = VirtualOracle.restriction(TableOracle(table), r, {t: 1})
    resolved = resolve_table(restriction)
    assert resolved.variables == r
    assert list(resolved.table) == [
        table.table[1],
        table.table[3],
        table.table[5],
        table.table[7],
    ]
    # A dense view of a virtual oracle reading the same table through a
    # restriction and an added variable: the same messages as the folds.
    y = MLE_Variable("y")
    G = VirtualOracle(
        [y, *r], [TableOracle(table)], [(1, (0,))], maps=[{t: 0, x0: r[0], x1: r[1]}]
    )
    view = view_module.prover_view(G, {}, strategy="dense")
    (expanded,) = view.tables
    want = table.evaluate({t: 0}, in_place=False)
    assert [expanded.table[i] for i in range(8)] == [
        want.table[i >> 1] for i in range(8)
    ]


def test_a_table_oracle_keeps_its_digest_until_the_table_changes(monkeypatch):
    from vfhe.piop import oracle as oracle_module

    table = MLE(variables=_vars("a0", "a1"), evaluations=[1, 2, 3, 4])
    oracle = TableOracle(table)
    calls = []
    digest = oracle_module.element_digest

    def counted(value):
        calls.append(1)
        return digest(value)

    monkeypatch.setattr(oracle_module, "element_digest", counted)
    first = oracle.digest()
    assert oracle.digest() == first and len(calls) == 1
    table.variables = _vars("b0", "b1")  # renamed: another table
    renamed = oracle.digest()
    assert renamed != first and len(calls) == 2
    table.evaluate({table.variables[0]: 1})  # bound in place: new entries
    assert oracle.digest() != renamed and len(calls) == 3
    oracle.polynomial = MLE(variables=_vars("a0", "a1"), evaluations=[1, 2, 3, 4])
    assert oracle.digest() == first and len(calls) == 4


def test_a_table_oracle_digest_follows_successive_renames():
    """The kept digest holds the variables it was computed for, so variables
    created after a rename can never be mistaken for them, and each rename
    gives the digest of the renamed table."""
    import gc
    import weakref

    table = MLE(variables=_vars("a0", "a1"), evaluations=[1, 2, 3, 4])
    oracle = TableOracle(table)
    oracle.digest()
    kept = [weakref.ref(v) for v in table.variables]
    table.variables = _vars("b0", "b1")
    table.variables = _vars("c0", "c1")
    gc.collect()
    assert all(ref() is not None for ref in kept)
    fresh = MLE(variables=table.variables, evaluations=[1, 2, 3, 4])
    assert oracle.digest() == TableOracle(fresh).digest()
    table.variables = _vars("d0", "d1")
    fresh = MLE(variables=table.variables, evaluations=[1, 2, 3, 4])
    assert oracle.digest() == TableOracle(fresh).digest()
