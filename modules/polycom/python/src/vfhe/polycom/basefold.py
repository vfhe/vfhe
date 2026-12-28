# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The basefold polynomial commitment scheme [ZCF24] over R_q or a field.

Structured as the standard four-algorithm PCS [ZCF24, Def. 8; BFS20]:
`Basefold` is the scheme (Setup = choosing the code; `commit` and `open`
are its algorithms), and `BasefoldEval` is the Eval protocol — a piop
`Protocol` discharging `Relation_Eval` in place of the terminal oracle
query, proving R_Eval = {[(C, z, y); f] : f(z) = y and C opens to f}
against the claim's commitment (its own field, or the scheme's record for
its oracle — the commitment is just the oracle's other form [ZCF24, §4],
so no separate relation or bridge protocol is needed). Committing and
evaluating are separate moments: `commit(f)` may run long before any IOP
exists (and its cost — the encoding and one Merkle tree — is paid once per
polynomial, however many evaluation claims follow); the resulting
commitment is *instance* data, riding on `Relation_Eval` statements, never
on the transcript. The prover's opening data is stored under the commitment
in `prover.witnesses`.

The commitment is a **Merkle root** over the level-d codeword
(`vfhe.crypto.Merkle`, BLAKE3): the RO-model instantiation of [ZCF24] §4's
ideal oracle, via the BCS compiler [BCS16]. It commits to the codeword's
adjacent *pairs*, one leaf each — the fold reads a pair, so a single path
authenticates both operands of a fold check ([ZCF24, Remark 9]'s packed
leaves), halving both the paths and the tree height. A layer schedule
(`Basefold`) widens a leaf to the `2^s` adjacent symbols that `s` folds
reduce to one. Note the
consequence for the security statement: binding is *computational*
(collision resistance) layered on the code-distance argument, where the
oracle-model version is information-theoretic — see `soundness_error`.

The evaluation claim f(z) == v is proved as the sumcheck claim
sum_b f(b) * eq~(z, b) == v, run for d rounds interleaved with folds of the
committed codeword — the same challenge r_s binds the round variable of the
sumcheck tables and folds the codeword, so the code's message stays the
coefficient vector of the partially-bound polynomial (see polycom.md for
the derivation and bibliography). The folds are grouped into layers by the
scheme's schedule, and the round that ends a layer publishes the folded
codeword as a root -- every round, under the default schedule of one fold
per layer; after the d folds the prover sends the remaining kappa-variable
table in the clear. The verifier checks the base sumcheck claim with its
own eq~ table, re-encodes that table into the level-0 codeword (which it
therefore holds in full, and which needs no tree), and spot-checks the
folds: a published bit-string challenge (`Verifier.challenge_bits`) is
expanded into `rep` query positions, distinct in the level-0 codeword
(`query_positions`), and the answers — for every layer from the top down,
the queried leaves and one multiproof for all of them
(`Merkle.open_multiproof`) — are checked against that layer's root and against
the value the previous layer's folds produced, and refolded with the
layer's challenges.

Merkle itself is a primitive here, not a `Relation` or a `Protocol`: it
carries computational binding with no challenges, rounds or reduction, so
it belongs to the compiler layer rather than the IOP layer (piop.md §7).
Fiat-Shamir sits above it and needs nothing from this module: it binds the
commitment by hashing the statement (sigma_0 = rho(x)) and derives both
samplers (`challenge`, `challenge_bits`) from the transcript, without
changing any message here.

**Hiding commitments.** `Basefold(code, schedule, hiding=True)`, over a
field code, commits so that a commitment and one evaluation proof show
nothing about the polynomial beyond the proof's statement. It has three
standard ingredients, as for FRI-type schemes (Aurora [BCRSVW19, §7.1];
[Dia25, Construction 4.1] for basefold):

- *Encoding randomness.* A table `f` of `2^n` entries is committed as the
  table `(f, U)` of `2^(n+1)` entries, `U` uniform: the polynomial
  `f + Y (U - f)` in one more variable `Y`, the last of the order, with
  `f` its restriction to `Y = 0`. The code encodes twice the committed
  size (`committed_table_size`). `Y` is the top variable of every base
  message, so the part in `Y` fills the upper half of the coefficients of
  every base message with uniform values. In the Reed-Solomon
  instantiation it is a uniform polynomial of degree below `2^n` times
  `X^(2^n)`, so any `2^n` symbols of the codeword are uniform whatever `f`
  is. In the general code the symbols of a *column*, the `2^d` positions
  above one base point, are an invertible image of the base messages'
  values at that point; with the base points distinct and nonzero, all the
  symbols of any `k0 / 2` columns are uniform whatever `f` is.
- *Salted leaves.* The commitment's tree is `Merkle.salted`, so the
  digests of a multiproof show nothing about the closed
  leaves. An opened leaf comes with its salt (`LayerAnswers.salts`).
- *A mask per proof.* The batched opening starts with the commitment to
  a uniform polynomial `R` of the code's size (`Basefold.commit_uniform_mask`) and its
  value at the point. `R` joins the bundle first, so the combination is
  `u = R + sum_c alpha^(c+1) f_c`, a uniform polynomial, and the run
  proves the value `v` the prover sends for it, which the verifier tests
  against `R(z) + sum_c alpha^(c+1) y_c`. `R(z)` is sent before `alpha`.

In a zero-knowledge run of `vfhe.piop` the claimed values and `R(z)` are
messages the verifier does not see, `v` and the run's messages are
shielded (`Transcript.write`), and that test is one equality test of the
run; the checks on the run's messages are made once
(`Verifier.check_shielded_messages`). In any other run the protocol is the
same evaluation protocol with one more polynomial, and shows the values.

A proof opens `rep` leaves of `2^schedule[0]` symbols, in distinct
columns. A commitment hides its polynomial while the leaves opened over
all its proofs fit what its randomness covers: `2^n` symbols in the
Reed-Solomon instantiation, `k0 / 2` columns in the general code. So
`BasefoldEval` takes at most `2^n / 2^schedule[0]` queries, or `k0 / 2`, and
a commitment hides through one proof, or as many as fit.
"""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any, cast

from vfhe.arith import (
    MLE,
    Field,
    FieldElement,
    FieldVector,
    MLE_Variable,
    Polynomial,
    Ring,
    RNSPolynomial,
)
from vfhe.arith.mle import native_table, vector_table
from vfhe.crypto import (
    DIGEST_LEN,
    SEED_BYTES,
    Merkle,
    chain_digest,
    entropy,
    hash_bytes,
    int_digest,
)
from vfhe.piop import (
    CommittedOracle,
    MessageSpace,
    OracleMessages,
    Protocol,
    Prover,
    Rejection,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
    Verifier,
    element_digest,
    exceptional_set_size,
)
from vfhe.piop.messages import table_from_message, table_message
from vfhe.piop.protocols.sumcheck.rounds import (
    interpolate_evals,
    prod_round_evals,
    prod_update_tables,
)
from vfhe.piop.relations import Relation_SumProd

from .code import FoldableRS

# `pair_digest` is re-exported here: the aliased form is what marks it
# as a public name of this module rather than an unused import.
from .code import pair_digest as pair_digest
from .field_code import FieldFoldableRS
from .queries import query_positions

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from vfhe.piop import Oracle

#: A coefficient table or a codeword, in whichever form the domain's code
#: takes: a list of ring elements, or one `FieldVector`. A `Basefold` is built
#: with the code matching its tables, so which of the two travels through the
#: protocol is fixed by that pairing rather than by any one signature here.
Word = Any


def _gather(word: Word, positions: list[int]) -> Word:
    """The symbols of `word` at `positions`, in the word's own form."""
    if isinstance(word, FieldVector):
        return word.query(array("Q", positions))
    return [word[i] for i in positions]


def _committed_table(f) -> bool:
    """Whether `f` is a table basefold can commit to: a dense evaluation-basis
    MLE over a ring (Polynomial entries) or over a field (a FieldVector)."""
    return native_table(f) or vector_table(f)


def _one(domain):
    """The multiplicative identity of the domain, as one of its elements."""
    if isinstance(domain, Field):
        return domain.one
    return Polynomial(domain).from_array([1])


class BasefoldCommitment:
    """A commitment to a multilinear polynomial: public instance data,
    created once by `Basefold.commit` and referenced by any number of
    `Relation_Eval` statements (across IOP runs — it never touches a
    transcript).

    `root` is the Merkle root of the level-d codeword's pair leaves, and
    `variables` the committed variables, whose order is the canonical order
    of evaluation points. Nothing else: the codeword itself is prover data
    (`BasefoldOpening`).
    """

    def __init__(self, variables: list, root: bytes):
        if len(root) != DIGEST_LEN:
            raise ValueError(f"a commitment root is {DIGEST_LEN} bytes")
        self.variables = list(variables)
        self.root = bytes(root)

    @property
    def num_vars(self) -> int:
        return len(self.variables)

    def digest(self) -> bytes:
        """The `piop.element_digest` hook: what a Fiat-Shamir chain absorbs
        when this commitment sits in a statement (the root already binds the
        codeword; the variables fix the point order)."""
        return hash_bytes(
            b"basefold-commitment" + self.root + element_digest(self.variables)
        )

    def __repr__(self) -> str:
        return f"BasefoldCommitment(vars={self.num_vars}, root={self.root.hex()[:16]}…)"


class BasefoldOpening:
    """The prover's data for one commitment — the witness of the evaluation
    claim, stored as `prover.witnesses[commitment]`.

    Holds the polynomial plus what commit already paid for and every
    evaluation proof reuses: the level-d codeword and its Merkle tree. The
    shape mirrors the `commit -> (Commitment, ProverData)` split of PCS
    implementations (arkworks' poly-commit, plonky3's `Pcs`).
    """

    __slots__ = ("polynomial", "tree", "word")

    def __init__(self, polynomial: MLE, word: Word, tree: Merkle) -> None:
        self.polynomial = polynomial
        self.word = word
        self.tree = tree

    def __repr__(self) -> str:
        return f"BasefoldOpening(vars={self.polynomial.num_vars}, n={len(self.word)})"


class Basefold:
    """The basefold PCS [ZCF24, Def. 8] over the domain of its code — R_q
    (`FoldableRS`) or a field (`FieldFoldableRS`): this object is the scheme
    (its `code` is the Setup output); `commit` / `open` below, and Eval is
    the `BasefoldEval` protocol, registered for `Relation_Eval`.

    `commit` returns the committed oracle (`piop.CommittedOracle`: the
    commitment, the variables and this scheme, what a statement names) and
    the opening. With `hiding` the commitments are hiding and the
    evaluation protocol shows no evaluation (module docstring): the scheme
    then commits to tables of `committed_table_size` entries, half of what the code
    encodes.
    `openings` is the *prover-side* map (commitment -> `BasefoldOpening`)
    `BasefoldEval` falls back to, filled by the commits made without a
    prover; a verifier's copy of a scheme simply never holds one, and the
    in-process sharing of this object is the same convention that lets a
    verifier hold table oracles it may only query.

    `schedule` groups the code's `d` folds into layers: `schedule[i]` folds
    make layer `i`, and only the codeword each layer starts from is committed,
    by a Merkle tree whose leaves are its fibers of `2^schedule[i]` adjacent
    symbols (the symbols those folds reduce to one). The counts are positive
    and sum to `d`; the default ``[1] * d`` commits every folded codeword over
    pair leaves. The commitment is the first layer's tree, so it depends on
    `schedule[0]`.
    """

    def __init__(
        self,
        code: FoldableRS | FieldFoldableRS,
        schedule: list[int] | None = None,
        hiding: bool = False,
    ):
        if hiding and not isinstance(code, FieldFoldableRS):
            raise ValueError("hiding commitments need a field code, FieldFoldableRS")
        if hiding and code.instantiation != "rs" and code.k0 < 2:
            raise ValueError(
                "hiding commitments over the general code need k0 >= 2: the "
                "encoding randomness is the upper half of every base message"
            )
        schedule = [1] * code.d if schedule is None else list(schedule)
        if not schedule or any(
            not isinstance(folds, int) or folds < 1 for folds in schedule
        ):
            raise ValueError(f"schedule must be positive fold counts, got {schedule}")
        if sum(schedule) != code.d:
            raise ValueError(
                f"schedule sums to {sum(schedule)} but the code has depth {code.d}"
            )
        self.code = code
        self.schedule = schedule
        #: Whether the commitments are hiding (module docstring).
        self.hiding = hiding
        #: How many entries a committed table has: the code's coefficients,
        #: or half of them when hiding, the other half being the encoding
        #: randomness.
        self.committed_table_size = code.k_d >> hiding
        #: The code level each layer starts from, top first, then the level
        #: the last layer ends at (0).
        self.levels = [code.d]
        for folds in schedule:
            self.levels.append(self.levels[-1] - folds)
        self.openings: dict[BasefoldCommitment, BasefoldOpening] = {}

    @property
    def domain(self):
        """The code's ring or field, where the committed tables' coefficients live."""
        code = self.code
        return code.ring if isinstance(code, FoldableRS) else code.field

    def digest(self) -> bytes:
        """A 32-byte digest of the scheme's public parameters: the code
        (`FoldableRS.digest` / `FieldFoldableRS.digest`), the layer
        schedule and whether the commitments are hiding."""
        parts = [b"basefold-hiding" if self.hiding else b"basefold"]
        parts += [self.code.digest()]
        parts += [int_digest(folds) for folds in self.schedule]
        return chain_digest(parts)

    def _check_polynomial(self, f) -> None:
        if not _committed_table(f):
            raise TypeError(
                "basefold commits to ring- or field-backed evaluation-basis MLEs"
            )
        if (1 << f.num_vars) != self.committed_table_size:
            raise ValueError(
                f"polynomial has 2^{f.num_vars} coefficients but the scheme "
                f"commits to {self.committed_table_size}"
            )

    def merkle_commit(
        self, word: Word, folds: int | None = None, salted: bool = False
    ) -> Merkle:
        """The Merkle tree commitment to a codeword — the vector-commitment
        step of the scheme, one leaf per fiber of `2^folds` adjacent symbols
        (digested by the code, `leaf_digests`), `folds` the first layer's
        count by default; its `root` is what travels (as the polynomial
        commitment or as a round message).

        The digests reach the tree **packed**, which is why nothing here
        builds a Python object per leaf. A codeword has a leaf per pair, so an
        object per leaf would be one on the way in and another on the way back
        out when the builder rejoined them -- at a large codeword more than
        either the hashing or the tree costs, and paid once per fold level as
        well as once per commit.
        """
        folds = self.schedule[0] if folds is None else folds
        digests = self.code.leaf_digests(word, 1 << folds)
        return Merkle.salted(digests) if salted else Merkle.from_digests(digests)

    def _sample_uniform_table(self, variables: list) -> MLE:
        """Return a new table over `variables` whose entries are uniform
        elements of the code's field."""
        field = cast("FieldFoldableRS", self.code).field
        entries = FieldVector(field, 1 << len(variables))
        entries.sample_random(entropy.bytes(SEED_BYTES))
        return MLE(field=field, variables=variables, evaluations=entries)

    def _append_encoding_randomness(self, f: MLE) -> MLE:
        """Return the table a hiding scheme encodes for `f`: `f`'s entries,
        then as many uniform ones, over `f`'s variables and one more, the
        last."""
        variables = [*f.variables, MLE_Variable("basefold/encoding_randomness")]
        randomness = self._sample_uniform_table(f.variables).table
        return MLE(
            field=f.field,
            variables=variables,
            evaluations=FieldVector.concat([f.table, randomness]),
        )

    def commit_uniform_mask(self) -> BasefoldOpening:
        """Sample a uniform table of the code's size and commit to it with
        salted leaves. Return its opening data. The evaluation protocol of
        a hiding scheme calls it once per proof, for the mask it adds to
        the committed polynomials."""
        count = self.code.k_d.bit_length() - 1
        table = self._sample_uniform_table(
            [MLE_Variable(f"basefold/mask{i}") for i in range(count)]
        )
        word = self.code.encode(table.to_coefficients().table)
        return BasefoldOpening(table, word, self.merkle_commit(word, salted=True))

    def commit(
        self, f: MLE, prover: Prover | None = None
    ) -> tuple[CommittedOracle, BasefoldOpening]:
        """Commit to f: encode, build the Merkle tree, return the committed
        oracle -- the root as the commitment, with the variables and this
        scheme -- and the codeword plus tree as the prover's opening data.

        Both costs are paid here, once. With `prover` given, the opening is
        installed on it and nowhere else: `witnesses[commitment] = opening`
        is what the evaluation protocol proves against, and
        `witnesses[oracle] = f` is the table a sumcheck prover folds when
        the oracle is one of its factors (`piop.resolve_table`); both live
        as long as that prover. Without one, the opening is recorded on the
        scheme (`openings`), where the evaluation protocol of any prover
        finds it, for as long as the scheme lives -- or store it yourself on
        whichever provers will run. Mutating the table after the commit
        breaks the binding.
        """
        self._check_polynomial(f)
        table = self._append_encoding_randomness(f) if self.hiding else f
        word = self.code.encode(table.to_coefficients().table)
        tree = self.merkle_commit(word, salted=self.hiding)
        commitment = BasefoldCommitment(f.variables, tree.root)
        opening = BasefoldOpening(table, word, tree)
        oracle = CommittedOracle(f.variables, commitment, self)
        if prover is None:
            self.openings[commitment] = opening
        else:
            prover.witnesses[oracle] = f
            prover.witnesses[commitment] = opening
        return oracle, opening

    def open(
        self, commitment: BasefoldCommitment, f, opening: BasefoldOpening | None = None
    ) -> bool:
        """The Open algorithm [ZCF24, Def. 8]: does `commitment` open to f?
        Re-encode, rebuild the tree, compare roots — so it is exactly as
        binding as the hash is collision-resistant.

        A hiding commitment opens with `opening`, what `commit` returned
        with it: the encoded table must start with `f`'s entries, and the
        tree is rebuilt with the opening's salts."""
        if not isinstance(f, MLE) or f.variables != commitment.variables:
            return False
        try:
            self._check_polynomial(f)
        except (TypeError, ValueError):
            return False
        if not self.hiding:
            return self.merkle_commit(
                self.code.encode(f.to_coefficients().table)
            ).root == (commitment.root)
        if opening is None:
            raise TypeError("a hiding commitment opens with its BasefoldOpening")
        table, salts = opening.polynomial, opening.tree.salts
        if (
            salts is None
            or not vector_table(table)
            or len(table.table) != self.code.k_d
            or table.table.view(0, self.committed_table_size) != f.table
        ):
            return False
        word: Word = self.code.encode(table.to_coefficients().table)
        digests = self.code.leaf_digests(word, 1 << self.schedule[0])
        if len(salts) != len(digests):
            return False
        return Merkle.salted(digests, salts).root == commitment.root


class BasefoldMessages(OracleMessages):
    """Oracle messages compiled with basefold: a table a protocol sends is
    committed, and the message is the commitment's Merkle root.

    Built from one `Basefold` scheme per table size, since a scheme's code
    has one dimension; `send` commits under the scheme whose
    `committed_table_size` is the table's size and installs the opening on
    the prover (`Basefold.commit`),
    and `receive` reads the root and names the `CommittedOracle`. The
    evaluation claims on those oracles are discharged by each scheme's
    `BasefoldEval`, which the caller registers for `Relation_Eval`.

    Tables of ``2^n`` entries for `n` in `sent` are not committed: their
    message is the entries, as in `OracleMessages`, and both parties name
    the table by a public `TableOracle`, since the verifier holds it whole;
    an evaluation claim on it is then decided by the verifier's own
    evaluation. `basefold_messages` sends the sizes that have no basefold
    parameters for a target soundness this way.

    A zero-knowledge run needs hiding schemes: the root of a hiding
    commitment is a shielded message, and the entries of a table in `sent`
    are masked like any other message. In any other run those entries show
    the table, whatever the schemes are.
    """

    def __init__(self, schemes: list[Basefold], sent: Iterable[int] = ()) -> None:
        self.schemes: dict[int, Basefold] = {}
        for scheme in schemes:
            num_vars = scheme.committed_table_size.bit_length() - 1
            if num_vars in self.schemes:
                raise ValueError(f"two schemes for tables of 2^{num_vars} entries")
            self.schemes[num_vars] = scheme
        #: The table sizes, as variable counts, whose entries are the message.
        self.sent = frozenset(sent)
        both = self.sent & self.schemes.keys()
        if both:
            raise ValueError(
                f"tables of 2^n entries for n in {sorted(both)} are both sent and "
                "committed"
            )

    @classmethod
    def from_code(
        cls,
        code: FoldableRS | FieldFoldableRS,
        num_vars: list[int],
        hiding: bool = False,
    ) -> BasefoldMessages:
        """One scheme per table size `2^n`, for `n` in `num_vars`, each under
        the default schedule over `code` truncated to the depth that size
        needs (`truncated`): one code's tables serve every size. Each `n` is
        at least ``log2(k0) + 1`` and at most ``log2(k_d)``; one less at both
        ends with `hiding`, whose schemes encode twice the table's size."""
        log_k0 = code.k0.bit_length() - 1
        smallest = log_k0 + 1 - hiding
        largest = code.k_d.bit_length() - 1 - hiding
        for n in num_vars:
            if not smallest <= n <= largest:
                raise ValueError(
                    f"a code with k0 = 2^{log_k0} and depth {code.d} serves "
                    f"tables of 2^n entries for n in [{smallest}, {largest}], "
                    f"got n = {n}"
                )
        return cls(
            [
                Basefold(code.truncated(n + hiding - log_k0), hiding=hiding)
                for n in num_vars
            ]
        )

    def digest(self) -> bytes:
        """The schemes by table size and the sizes sent in the clear."""
        parts = [b"basefold-messages"]
        for num_vars in sorted(self.schemes):
            parts += [int_digest(num_vars), self.schemes[num_vars].digest()]
        parts += [int_digest(num_vars) for num_vars in sorted(self.sent)]
        return chain_digest(parts)

    def _scheme(self, num_vars: int) -> Basefold:
        scheme = self.schemes.get(num_vars)
        if scheme is None:
            raise ValueError(
                f"no scheme for tables of 2^{num_vars} entries; there are "
                f"schemes for 2^n entries with n in {sorted(self.schemes)}"
                + (
                    f" and tables sent for n in {sorted(self.sent)}"
                    if self.sent
                    else ""
                )
            )
        return scheme

    def send(self, prover: Prover, label: str, table: MLE) -> Oracle:
        if table.num_vars in self.sent:
            prover.iop.transcript.write(label, table_message(table))
            return TableOracle(table, public=True)
        scheme = self._scheme(table.num_vars)
        oracle, _ = scheme.commit(table, prover=prover)
        prover.iop.transcript.write(
            label, oracle.commitment.root, shielded=scheme.hiding
        )
        return oracle

    async def receive(
        self, verifier: Verifier, label: str, variables: list, field: Any
    ) -> Oracle:
        if len(variables) in self.sent:
            oracle = await super().receive(verifier, label, variables, field)
            return TableOracle(cast("TableOracle", oracle).polynomial, public=True)
        scheme = self._scheme(len(variables))
        root = await verifier.iop.transcript.read(
            label, MessageSpace.byte_string(DIGEST_LEN), shielded=scheme.hiding
        )
        if root is None:
            # A zero-knowledge run also runs the verifier before the prover
            # has sent anything, only to learn which messages it reads.
            root = bytes(DIGEST_LEN)
        return CommittedOracle(variables, BasefoldCommitment(variables, root), scheme)


def basefold_soundness_error(
    size: int,
    d: int,
    num_vars: int,
    rep: int,
    gamma: float,
    delta: float,
    claims: int = 1,
    polynomials: int = 1,
) -> float:
    """`BasefoldEval.soundness_error` from the quantities it depends on: a
    code of depth `d`, tables of `2^num_vars` entries, `rep` queries and
    challenges from a set of `size` elements; that method has the expression
    and its terms."""
    error = 2 * d / (gamma**3 * size) + (1 - delta + gamma * d) ** rep
    if claims > 1:
        error += (2 * num_vars + claims - 1) / size
    return error + (polynomials - 1) / size


class BasefoldEval(Protocol):
    """Basefold's Eval protocol: discharges `Relation_Eval` statements
    against the scheme's code, replacing the terminal oracle query.

    Register with `iop.register(Relation_Eval, BasefoldEval(scheme))`;
    the registry keys it by `scheme`, so it receives the evaluation claims
    on the oracles committed under that scheme (`CommittedOracle`s, as
    `commit` returns them) and proves each against the commitment its
    oracle carries. A claim on any other oracle is a `TypeError`. This is
    [CHMMVW20]'s "queries become opening claims" done in place — no
    separate relation, since the commitment is just the oracle's other
    form [ZCF24, §4].

    It is a bundle protocol, and its bundle is every pending claim on the
    oracles committed under its scheme (`bundle_key`): the driver hands
    them over once no other statement can produce another. A single claim
    is opened by one basefold run; several, at any points and on any of the
    scheme's commitments, are opened together by one sumcheck to a common
    point and one basefold run on a random linear combination
    (`_prove_batch`, [CCCFGS26, §7, Figs. 3-4]).

    The prover's witness is the `BasefoldOpening`, from
    `prover.witnesses[commitment]` (falling back to the scheme's own
    records, which commit() filled); the verifier works from the root
    alone. The code's dimension k_d must equal 2^num_vars of the
    commitment, and its depth d must not exceed num_vars (kappa =
    num_vars - d variables remain in the clear base table).
    """

    reduces_from: type[Relation] = Relation_Eval
    reduces_to: tuple[type[Relation], ...] = ()
    supported_domains: tuple[type, ...] = (Ring, Field)
    batching = True  # receives every pending claim under its scheme at once

    def __init__(self, scheme: Basefold, rep: int = 32):
        if rep >= scheme.code.n0:
            raise ValueError(
                f"rep = {rep} query positions but the base codeword has only "
                f"{scheme.code.n0}: the queries must land on distinct "
                "positions of the level-0 codeword (the one the verifier "
                "holds in full), so it must be larger than their number"
            )
        opened_symbols = rep << scheme.schedule[0]
        if scheme.hiding and scheme.code.instantiation == "rs":
            if opened_symbols > scheme.committed_table_size:
                raise ValueError(
                    f"one proof opens {opened_symbols} symbols of a committed "
                    "codeword, and the encoding randomness covers "
                    f"{scheme.committed_table_size}"
                )
        elif scheme.hiding and 2 * rep > scheme.code.k0:
            raise ValueError(
                f"one proof opens {rep} columns of a committed codeword, and the "
                f"encoding randomness of the general code covers k0 / 2 = "
                f"{scheme.code.k0 // 2}: rep = {rep} needs a code with "
                f"k0 >= {1 << (2 * rep - 1).bit_length()}"
            )
        self.scheme = scheme
        self.code = scheme.code
        self.rep = rep
        #: The messages of a hiding scheme's evaluation proof are shielded.
        self.has_shielded_messages = scheme.hiding
        #: The ring or field of the committed tables' coefficients, where
        #: every challenge of this protocol is drawn, whatever the IOP's
        #: domain is.
        self.domain = scheme.domain

    def parameters(self) -> tuple:
        return (self.scheme, self.rep)

    def soundness_error(
        self,
        statement: Statement,
        domain,
        gamma: float,
        delta: float,
        claims: int = 1,
        polynomials: int = 1,
    ) -> float | None:
        """The information-theoretic part,
        2d / (gamma^3 |A|) + (1 - delta + gamma * d)^rep [ZCF24], per
        RNS-prime component (|A| = the residue field size). `gamma` and
        `delta` are the caller's, subject to the theorem's conditions
        (polycom.md): `delta` is the proximity parameter, which must satisfy
        delta < J_gamma(J_gamma(Delta)) and 3 delta - d gamma < Delta for the
        code's relative distance Delta (`self.code.relative_distance()`);
        `basefold_parameters` gives the largest one. None if |A| is unknown.

        For a bundle of `claims` evaluation claims on `polynomials` distinct
        polynomials, opened together, the batching adds
        (2l + claims - 1) / |A| for the common-point sumcheck when
        claims > 1 [CCCFGS26, §7.1] (l = the number of variables; the bound
        holds whether or not the points coincide) and
        (polynomials - 1) / |A| for the random linear combination
        [CCCFGS26, §7.2, Lemma 5]. A hiding scheme's mask is one more
        polynomial of the combination, counted here.

        With Merkle commitments this is no longer the whole story: binding
        is computational, so the argument's error also carries the hash's
        collision term ([ZCF24, Thm. 4] reduces one to the other). That term
        is a property of BLAKE3 and the security parameter, not of these
        protocol parameters, so it is deliberately not folded in here.

        The bound is stated for [ZCF24]'s protocol, which commits every
        folded codeword: the default schedule. Under a schedule that groups
        several folds into a layer, the codewords inside a layer are not
        committed; the same expression is returned, and that case is not
        covered by the cited theorem.
        """
        size = exceptional_set_size(domain)
        if size is None:
            return None
        return basefold_soundness_error(
            size,
            self.code.d,
            self.code.k_d.bit_length() - 1,
            self.rep,
            gamma,
            delta,
            claims,
            polynomials + self.scheme.hiding,
        )

    def _check_statement(self, statement: Statement) -> BasefoldCommitment:
        """The commitment this claim is proved against: the one its oracle
        carries."""
        (oracle,) = statement.oracles
        commitment = getattr(oracle, "commitment", None)
        if not isinstance(oracle, CommittedOracle) or not isinstance(
            commitment, BasefoldCommitment
        ):
            raise TypeError(
                "the evaluation claim is not on a basefold-committed oracle; "
                "name the oracle scheme.commit(f) returned"
            )
        if oracle.scheme is not self.scheme:
            raise TypeError(
                "the evaluation claim is on an oracle committed under another "
                "scheme; register that scheme's evaluation protocol"
            )
        if (1 << commitment.num_vars) != self.scheme.committed_table_size:
            raise ValueError(
                f"commitment has 2^{commitment.num_vars} coefficients but "
                f"the scheme commits to {self.scheme.committed_table_size}"
            )
        return commitment

    def _claimed_table(
        self, opening: BasefoldOpening, commitment: BasefoldCommitment
    ) -> MLE:
        """Return the table the claims on `commitment` are about: the
        opening's table, or for a hiding scheme its first half, the part
        without the encoding randomness, over the commitment's variables.
        Raises `TypeError` when the opening does not match the
        commitment."""
        f = opening.polynomial
        count = commitment.num_vars
        if (
            not _committed_table(f)
            or (1 << f.num_vars) != self.code.k_d
            or f.variables[:count] != commitment.variables
        ):
            raise TypeError("the opening does not match the commitment")
        if not self.scheme.hiding:
            return f
        return MLE(
            field=f.field,
            variables=commitment.variables,
            evaluations=f.table.view(0, 1 << count),
        )

    def query_positions(self, seed: bytes) -> tuple[int, ...]:
        """The `rep` spot-check positions derived from a bit-string
        challenge: leaf indices of the commitment's tree, in
        ``[0, n_d / 2^schedule[0])`` -- pair indices at level d under the
        default schedule.

        This scheme's geometry handed to `polycom.query_positions`, which is
        where the sampler and its rejection rule are: a leaf index is a
        position of the codeword the first layer ends at, so a walk from it
        consumes that level's `levels[1]` index bits to reach the level-0
        codeword, and the positions are rejection-sampled to land there
        pairwise distinct. The constructor's `rep < n0` guarantees
        termination.

        Deterministic in the seed, so both parties derive the same positions
        from the published challenge — the prover to answer, the verifier to
        check.
        """
        schedule = self.scheme.schedule
        return query_positions(
            seed, self.code.n_d >> schedule[0], self.scheme.levels[1], self.rep
        )

    def _walk(self, query: int) -> list[tuple[int, int]]:
        """The (leaf index, offset) chain one query position visits, one entry
        per layer, top first.

        Refolding leaf `j` of a layer yields the single value `W[j]` of the
        codeword the layer ends at, which is the next layer's starting
        codeword: there it sits in leaf ``j >> s`` at offset ``j & (2^s - 1)``,
        `s` that layer's fold count. So the walk is forced: with only
        authenticated leaves the verifier must reuse the value it just
        derived, which is what chains the layers together (and what makes the
        queries a proximity test rather than independent ones). The first
        layer has no value coming in, and its offset is 0.
        """
        steps, j = [(query, 0)], query
        for folds in self.scheme.schedule[1:]:
            steps.append((j >> folds, j & ((1 << folds) - 1)))
            j >>= folds
        return steps

    def bundle_key(self, oracle) -> Any:
        """Claims on every oracle committed under this protocol's scheme form
        one bundle, which `prove` opens together; any other oracle keeps a
        bundle of its own."""
        if isinstance(oracle, CommittedOracle) and oracle.scheme is self.scheme:
            return ("scheme", id(self.scheme))
        return id(oracle)

    def _bundle(
        self, statements: list[Statement]
    ) -> tuple[list[BasefoldCommitment], list[int], list[list]]:
        """The bundle's distinct commitments, in order of first appearance;
        for each claim, the index of its commitment in that list; and for
        each claim, its point read in its commitment's variable order (the
        order the tables are laid out in, so claims on different polynomials
        pair positionally)."""
        commitments: list[BasefoldCommitment] = []
        owners, points = [], []
        for statement in statements:
            commitment = self._check_statement(statement)
            index = next(
                (i for i, c in enumerate(commitments) if c is commitment), None
            )
            if index is None:
                index = len(commitments)
                commitments.append(commitment)
            owners.append(index)
            points.append([statement.point[v] for v in commitment.variables])
        return commitments, owners, points

    async def prove(
        self, prover: Prover, statements: list[Statement]
    ) -> list[Statement]:
        # The driver hands over every pending claim on the oracles committed
        # under this scheme at once, in path order (identical on both sides).
        if len(statements) == 1 and not self.scheme.hiding:
            await self._prove_one(prover, statements[0])
        else:
            await self._prove_batch(prover, statements)
        return []

    def _opening(
        self, prover: Prover, commitment: BasefoldCommitment
    ) -> BasefoldOpening:
        """The prover's opening of `commitment`: `prover.witnesses`, or the
        scheme's own record, which commit() filled (and which is then
        installed on the prover, so a pipeline needs no manual step)."""
        opening = prover.witnesses.get(commitment)
        if opening is None:
            opening = self.scheme.openings.get(commitment)
            if opening is not None:
                prover.witnesses[commitment] = opening
        if opening is None:
            raise LookupError(
                "no opening for this commitment: store the BasefoldOpening "
                "commit() returned under prover.witnesses[commitment]"
            )
        if not isinstance(opening, BasefoldOpening):
            raise TypeError(
                "the witness for a basefold commitment must be the "
                "BasefoldOpening commit() returned"
            )
        return opening

    async def _prove_one(self, prover: Prover, statement: Statement) -> None:
        await statement.resolved()
        commitment = self._check_statement(statement)
        opening = self._opening(prover, commitment)
        f = opening.polynomial
        if not _committed_table(f) or f.variables != commitment.variables:
            raise TypeError("the opening does not match the commitment")
        iop = prover.iop
        if iop is None:
            raise RuntimeError("this party is not bound to an IOP")
        label = f"basefold{statement.path}"
        zs = [statement.point[v] for v in commitment.variables]
        size = 1 << self.scheme.schedule[0]
        run = _ProverRun(
            self,
            label,
            f,
            zs,
            opening.word,
            lambda positions: _layer_answers(
                self.code, opening.word, opening.tree, positions, size
            ),
        )
        await run.fold(iop)
        # The query phase, which only exists once the codewords are roots:
        # the verifier cannot read a committed vector, so query positions are
        # derived from a published bit-string challenge (either party may
        # draw it; honesty = only after h0 is written) and the prover answers
        # them with the leaves and the multiproof of every layer's tree.
        queries = self.query_positions(
            await iop.verifier.challenge_bits(f"{label}/queries")
        )
        iop.transcript.write(f"{label}/answers", run.answers(queries))

    async def verify(
        self, verifier: Verifier, statements: list[Statement]
    ) -> list[Statement]:
        if len(statements) == 1 and not self.scheme.hiding:
            await self._verify_one(verifier, statements[0])
        else:
            await self._verify_batch(verifier, statements)
        return []

    async def _verify_one(self, verifier: Verifier, statement: Statement) -> None:
        await statement.resolved()
        commitment = self._check_statement(statement)
        iop = verifier.iop
        if iop is None:
            raise RuntimeError("this party is not bound to an IOP")
        domain = self.domain
        label = f"basefold{statement.path}"
        zs = [statement.point[v] for v in commitment.variables]
        size = 1 << self.scheme.schedule[0]
        run = _VerifierRun(
            self,
            label,
            zs,
            statement.value,
            lambda answers, positions: _check_layer(
                self.code, label, self.code.d, commitment.root, answers, positions, size
            ),
        )
        await run.fold(iop, verifier, domain)
        queries = self.query_positions(
            await verifier.challenge_bits(f"{label}/queries")
        )
        run.check(queries, await iop.transcript.read(f"{label}/answers"))

    async def _prove_batch(self, prover: Prover, statements: list[Statement]) -> None:
        """The batched opening [CCCFGS26, §7, Figs. 3-4] of M > 1 claims
        f_{c(m)}(z_m) = y_m on C distinct committed polynomials.

        1. Common point (Fig. 3; skipped when every z_m is the same point):
           the verifier draws s, and a sumcheck over the l variables proves
           ``sum_b h(b) = sum_m s^m y_m`` for
           ``h(b) = sum_m s^m eq~(z_m, b) f_{c(m)}(b)``. It ends at a point r;
           the prover sends q_c = f_c(r) for every polynomial, and the
           verifier checks the last round against
           ``h(r) = sum_m s^m eq~(z_m, r) q_{c(m)}``. With one point z, r = z
           and q_c is the claimed value.
        2. Common-point opening (Fig. 4): the verifier draws alpha (when
           C > 1), and one basefold run proves u(r) = sum_c alpha^c q_c for
           ``u = sum_c alpha^c f_c``, on the codeword sum_c alpha^c pi_c of
           the committed ones -- the code is linear. A query on the first
           layer is answered by each commitment's leaves and multiproof, and the
           verifier combines the authenticated leaves with the same alphas.
        """
        for statement in statements:
            await statement.resolved()
        commitments, owners, points = self._bundle(statements)
        openings = [self._opening(prover, c) for c in commitments]
        fs = [
            self._claimed_table(opening, commitment)
            for opening, commitment in zip(openings, commitments, strict=True)
        ]
        iop = prover.iop
        if iop is None:
            raise RuntimeError("this party is not bound to an IOP")
        label = f"basefold{statements[0].path}"
        domain = fs[0].ring if fs[0].ring is not None else fs[0].field
        one = _one(domain)

        point, values = await _prove_common_point(
            iop, label, domain, fs, owners, points, [s.value for s in statements]
        )

        polynomials = [opening.polynomial for opening in openings]
        if self.scheme.hiding:
            # The mask joins the bundle first, so with coefficient one, and
            # its value is sent before alpha is drawn. The point gets a
            # zero for the variable of the encoding randomness.
            mask = self.scheme.commit_uniform_mask()
            point = [*point, cast("Field", domain).zero]
            mask_value = mask.polynomial.evaluate(point, in_place=False).constant()
            iop.transcript.write(f"{label}/mask", mask.tree.root, shielded=True)
            iop.transcript.write(f"{label}/mask/value", mask_value)
            openings = [mask, *openings]
            polynomials = [mask.polynomial, *polynomials]
            values = [mask_value, *values]

        size = 1 << self.scheme.schedule[0]
        if len(polynomials) == 1:
            u, word = polynomials[0], openings[0].word

            def top_answer(positions: list[int]) -> Any:
                return _layer_answers(
                    self.code, openings[0].word, openings[0].tree, positions, size
                )
        else:
            alphas = _powers(
                await iop.verifier.challenge(f"{label}/alpha", domain),
                len(polynomials),
                one,
            )
            u = polynomials[0].scale(alphas[0])
            for f, alpha in zip(polynomials[1:], alphas[1:], strict=True):
                term = f.scale(alpha)
                term.variables = u.variables  # the tables pair positionally
                u = u + term
            word = _combination([opening.word for opening in openings], alphas)
            if self.scheme.hiding:
                # The value of the masked combination, which the run proves.
                value = None
                for alpha, v in zip(alphas, values, strict=True):
                    value = alpha * v if value is None else value + alpha * v
                iop.transcript.write(f"{label}/value", value, shielded=True)

            def top_answer(positions: list[int]) -> Any:
                return tuple(
                    _layer_answers(
                        self.code, opening.word, opening.tree, positions, size
                    )
                    for opening in openings
                )

        run = _ProverRun(self, label, u, point, word, top_answer)
        await run.fold(iop)
        queries = self.query_positions(
            await iop.verifier.challenge_bits(f"{label}/queries")
        )
        iop.transcript.write(
            f"{label}/answers",
            run.answers(queries),
            shielded=self.has_shielded_messages,
        )

    async def _verify_batch(
        self, verifier: Verifier, statements: list[Statement]
    ) -> None:
        """The verifier's half of `_prove_batch`."""
        for statement in statements:
            await statement.resolved()
        commitments, owners, points = self._bundle(statements)
        iop = verifier.iop
        if iop is None:
            raise RuntimeError("this party is not bound to an IOP")
        domain = self.domain
        label = f"basefold{statements[0].path}"
        one = _one(domain)

        point, values = await _verify_common_point(
            verifier,
            label,
            domain,
            len(commitments),
            owners,
            points,
            [s.value for s in statements],
        )

        roots = [commitment.root for commitment in commitments]
        hiding = self.scheme.hiding
        if hiding:
            mask_root = await iop.transcript.read(
                f"{label}/mask", MessageSpace.byte_string(DIGEST_LEN), shielded=True
            )
            mask_value = await iop.transcript.read(
                f"{label}/mask/value", MessageSpace.element(domain)
            )
            roots = [mask_root, *roots]
            values = [mask_value, *values]
            point = [*point, cast("Field", domain).zero]

        size = 1 << self.scheme.schedule[0]
        if len(roots) == 1:
            value = values[0]

            def top_check(answers, positions) -> Word:
                return _check_layer(
                    self.code,
                    label,
                    self.code.d,
                    roots[0],
                    answers,
                    positions,
                    size,
                )
        else:
            alphas = _powers(
                await verifier.challenge(f"{label}/alpha", domain),
                len(roots),
                one,
            )
            value = None
            for alpha, v in zip(alphas, values, strict=True):
                value = alpha * v if value is None else value + alpha * v
            if hiding:
                # The run proves the value the prover sent for the masked
                # combination; it must be the combination of the claims.
                sent_value = await iop.transcript.read(
                    f"{label}/value", MessageSpace.element(domain), shielded=True
                )
                if not (value == sent_value):
                    raise Rejection(f"{label}: the combination's value does not match")
                value = sent_value

            def top_check(answers, positions) -> Word:
                if not isinstance(answers, tuple) or len(answers) != len(roots):
                    raise Rejection(f"{label}: malformed first-layer answers")
                blocks = [
                    _check_layer(
                        self.code,
                        label,
                        self.code.d,
                        root,
                        answer,
                        positions,
                        size,
                        hiding,
                    )
                    for answer, root in zip(answers, roots, strict=True)
                ]
                return _combination(blocks, alphas)

        opening = (verifier, label, domain, point, value, top_check)
        if hiding:
            # Every message of the opening is shielded.
            await verifier.check_shielded_messages(self._verify_opening, *opening)
        else:
            await self._verify_opening(*opening)

    async def _verify_opening(
        self,
        verifier: Verifier,
        label: str,
        domain: Any,
        point: list,
        value: Any,
        top_check: Callable[[Any, list[int]], Word],
    ) -> None:
        """Verify the run that opens the first layer's word, checked by
        `top_check`, to `value` at `point`: the fold rounds, then the
        answers at the query positions."""
        iop = verifier.iop
        run = _VerifierRun(self, label, point, value, top_check)
        await run.fold(iop, verifier, domain)
        queries = self.query_positions(
            await verifier.challenge_bits(f"{label}/queries")
        )
        answers = await iop.transcript.read(
            f"{label}/answers", shielded=self.has_shielded_messages
        )
        run.check(queries, answers)


class LayerAnswers:
    """The answers of one committed layer to a run's query positions: the
    leaves at those positions and the multiproof that authenticates them.

    A leaf is a fiber of adjacent symbols of a codeword (`fiber_at`).
    `leaves` holds one word per codeword under the layer's tree, in the
    codeword's own form (a `FieldVector` for a field code, a list of ring
    elements for a ring code): the queried fibers end to end, in query
    order (`fibers_at`). A tree over one codeword has one word; a tree
    whose leaf joins the leaves of several codewords has one per codeword.
    `multiproof` is the one opening of all those leaves together, as
    `Merkle.open_multiproof` writes it: the digests the leaves do not give,
    each once. `salts` holds the leaves' salts end to end, in query order,
    for a tree with salted leaves, and is empty otherwise.

    For example, for queries at leaf indices ``[5, 2]`` of a codeword `w`
    with fibers of 2 symbols, the word is ``[w[10], w[11], w[4], w[5]]``,
    and `multiproof` is the multiproof of leaves 2 and 5.

    Its transcript digest hashes each word whole, and the multiproof's
    bytes once.
    """

    __slots__ = ("leaves", "multiproof", "salts")

    def __init__(self, leaves: tuple, multiproof: bytes, salts: bytes = b"") -> None:
        self.leaves = leaves
        self.multiproof = multiproof
        self.salts = salts

    def digest(self) -> bytes:
        """Return the transcript digest: a tag, one hash per word of leaves,
        then one hash of the multiproof's bytes. `leaves` other than a tuple, which
        no honest prover sends, is digested whole as any other message is."""
        parts = [b"layer-answers"]
        if isinstance(self.leaves, tuple):
            parts += [_word_digest(word) for word in self.leaves]
        else:
            parts.append(element_digest(self.leaves))
        parts.append(element_digest(self.multiproof))
        if self.salts:
            parts.append(element_digest(self.salts))
        return chain_digest(parts)

    def __repr__(self) -> str:
        return (
            f"LayerAnswers({len(self.leaves)} word(s), "
            f"{len(self.multiproof)} multiproof bytes)"
        )


def _word_digest(word) -> bytes:
    """One hash of a word of leaves: `FieldVector.digest` for a vector,
    `RNSPolynomial.digest_sequence` of the elements for a list of ring
    elements. Anything else, which no honest prover sends, is digested as
    any other message is."""
    if isinstance(word, FieldVector):
        return word.digest()
    if isinstance(word, list | tuple) and all(
        isinstance(e, RNSPolynomial) for e in word
    ):
        return hash_bytes(b"ring-word" + RNSPolynomial.digest_sequence(list(word)))
    return element_digest(word)


def _layer_answers(
    code, word: Word, tree: Merkle, positions: list[int], size: int
) -> LayerAnswers:
    """Answer the queries at leaf indices `positions` of the layer committed
    as `word` under `tree`. Return a `LayerAnswers` with one word (the
    fibers of `size` symbols at `positions`, end to end) and the leaves'
    multiproof."""
    return LayerAnswers(
        (code.fibers_at(word, positions, size),),
        tree.open_multiproof(positions),
        b"" if tree.salts is None else tree.salts_at(positions),
    )


def _same_point(points: list[list]) -> bool:
    """Whether every claim of a bundle is at the same point."""
    return all(
        all(a == b for a, b in zip(z, points[0], strict=True)) for z in points[1:]
    )


def _powers(x, n: int, one) -> list:
    """1, x, ..., x^(n-1)."""
    out = [one]
    for _ in range(1, n):
        out.append(out[-1] * x)
    return out


async def _prove_common_point(
    iop,
    label: str,
    domain,
    fs: list[MLE],
    owners: list[int],
    points: list,
    claimed: list,
) -> tuple[list, list]:
    """Reduce claims on several polynomials at several points to one value
    per polynomial at one point: the prover's half [CCCFGS26, §7, Fig. 3].

    Claim `m` says that polynomial ``fs[owners[m]]`` takes ``claimed[m]``
    at ``points[m]``. Returns ``(point, values)``: the common point, and
    the value of every polynomial there.

    When the points differ, the verifier draws `s` and a sumcheck over
    the variables proves ``sum_b h(b) = sum_m s^m claimed[m]`` for
    ``h(b) = sum_m s^m eq~(points[m], b) fs[owners[m]](b)``. Its challenges
    are the common point, and the prover sends every polynomial's value
    there. The messages are written under ``{label}/point/``. When every
    point is the same, nothing is sent: it is the common point, and the
    values are the claimed ones.
    """
    one = _one(domain)
    if _same_point(points):
        point = points[0]
        values = [claimed[owners.index(c)] for c in range(len(fs))]
    else:
        s = await iop.verifier.challenge(f"{label}/point/s", domain)
        powers = _powers(s, len(claimed), one)
        # h = sum_c f_c * E_c, with E_c the sum of s^m eq~(z_m, .) over
        # the claims on f_c, so a round is one product per polynomial.
        weights = [
            _eq_combination(
                domain,
                [points[m] for m in range(len(claimed)) if owners[m] == c],
                [powers[m] for m in range(len(claimed)) if owners[m] == c],
                f.variables,
            )
            for c, f in enumerate(fs)
        ]
        tables = list(fs)
        point = []
        for t in range(len(points[0])):
            evals = None
            for f, e in zip(tables, weights, strict=True):
                term = prod_round_evals([f, e])
                evals = (
                    term
                    if evals is None
                    else tuple(a + b for a, b in zip(evals, term, strict=True))
                )
            iop.transcript.write(f"{label}/point/g{t}", evals)
            r = await iop.verifier.challenge(f"{label}/point/r{t}", domain)
            point.append(r)
            tables = [
                f.evaluate({f.variables[0]: r}, in_place=f is not fs[c])
                for c, f in enumerate(tables)
            ]
            weights = [e.evaluate({e.variables[0]: r}, in_place=True) for e in weights]
        values = [f.constant() for f in tables]
        iop.transcript.write(f"{label}/point/q", tuple(values))
    return point, values


async def _verify_common_point(
    verifier: Verifier,
    label: str,
    domain,
    count: int,
    owners: list[int],
    points: list,
    claimed: list,
) -> tuple[list, list]:
    """Reduce claims on `count` polynomials at several points to one value
    per polynomial at one point: the verifier's half [CCCFGS26, §7, Fig. 3].

    Claim `m` says that polynomial ``owners[m]`` takes ``claimed[m]`` at
    ``points[m]``. Returns ``(point, values)``: the common point, and the
    value the prover gives for every polynomial there. Those values are
    claims still to be proven. With every point the same, nothing is read
    and the values are the claimed ones.

    Raises `Rejection` when a round of the sumcheck does not sum to the
    running claim, when the values sent do not match its last round, and,
    for claims at one point, when two claims on one polynomial differ.
    """
    one = _one(domain)
    if _same_point(points):
        point = points[0]
        values = [claimed[owners.index(c)] for c in range(count)]
        for value, c in zip(claimed, owners, strict=True):
            if not (value == values[c]):
                raise Rejection(
                    f"{label}: two values claimed for one polynomial at one point"
                )
    else:
        s = await verifier.challenge(f"{label}/point/s", domain)
        powers = _powers(s, len(claimed), one)
        claim = None
        for power, value in zip(powers, claimed, strict=True):
            term = power * value
            claim = term if claim is None else claim + term
        point = []
        for t in range(len(points[0])):
            evals = await verifier.iop.transcript.read(
                f"{label}/point/g{t}", MessageSpace.elements(domain, 3)
            )
            if not (evals[0] + evals[1] == claim):
                raise Rejection(f"{label} point round {t}: g(0) + g(1) != claim")
            r = await verifier.challenge(f"{label}/point/r{t}", domain)
            point.append(r)
            claim = interpolate_evals(evals, r)
        values = await verifier.iop.transcript.read(
            f"{label}/point/q", MessageSpace.elements(domain, count)
        )
        # Whole-vector operations when the values are elements of the
        # field; the operators for a ring, and for values of a field
        # that are not its elements.
        if isinstance(domain, Field) and all(
            isinstance(q, FieldElement) for q in values
        ):
            expected = _eq_combination_at(
                domain, points, powers, [values[c] for c in owners], point
            )
        else:
            expected = None
            for power, c, z in zip(powers, owners, points, strict=True):
                term = power * _eq_at(z, point, one) * values[c]
                expected = term if expected is None else expected + term
        if not (expected == claim):
            raise Rejection(f"{label}: the common-point values do not match")
    return point, values


def _eq_combination(domain, points: list, coefficients: list, variables: list) -> MLE:
    """Build the table of ``sum_m coefficients[m] * eq~(points[m], .)`` over
    `variables`.

    Each eq~ table is added into the sum as soon as it is built, so besides
    the sum only one eq~ table exists at a time, whatever the number of
    points. Over a field the sum is updated in place; over a ring it is
    rebuilt on each addition, so a third table exists while that happens.

    Over a field, a point whose last coordinates are each 0 or 1 adds into
    one block of the table only. Those coordinates are the table's top
    index bits, and eq~(z, b) is zero unless b agrees with z on them. So
    the point's eq~ table is built over the other variables and added into
    the block of entries whose top bits equal those coordinates.
    """
    if isinstance(domain, Field):
        n = len(variables)
        total = FieldVector(domain, 1 << n)
        # `view` takes blocks whose start and length are multiples of the
        # padding unit, so at least log2(padding unit) variables stay free.
        min_free = min(n, (total.padding_unit - 1).bit_length())
        for point, coefficient in zip(points, coefficients, strict=True):
            free = _boolean_tail_start(point, min_free, domain)
            offset = sum(1 << j for j in range(free, n) if point[j] == domain.one)
            block = total.view(offset, 1 << free)
            block.fma(MLE.eq(domain, point[:free]).table, coefficient, out=block)
        return MLE(field=domain, variables=variables, evaluations=total)
    total = MLE.eq(domain, points[0], variables=variables).scale(coefficients[0])
    for point, coefficient in zip(points[1:], coefficients[1:], strict=True):
        term = MLE.eq(domain, point, variables=variables)
        if vector_table(total):
            total.table.fma(term.table, coefficient, out=total.table)
        else:
            total = MLE.linear_combination([total, term], [1, coefficient])
        del term  # freed before the next one is built
    return total


def _boolean_tail_start(point: list, min_free: int, field: Field) -> int:
    """Return the smallest ``f >= min_free`` such that every coordinate of
    `point` from index `f` on is 0 or 1 in `field`.

    For example, with ``min_free = 1``, the point ``[r, 1, 0]`` (r neither
    0 nor 1) gives 1, ``[0, r, 1]`` gives 2, and ``[0, 1]`` gives 1.
    """
    free = len(point)
    while free > min_free and (
        point[free - 1] == field.zero or point[free - 1] == field.one
    ):
        free -= 1
    return free


def _eq_combination_at(
    field: Field, points: list, coefficients: list, values: list, r: list
) -> FieldElement:
    """Return ``sum_m coefficients[m] * values[m] * eq~(points[m], r)`` over
    a field, computed with whole-vector operations across the points.

    The running vector starts as the products ``coefficients[m] *
    values[m]``. For each coordinate k, the vector of the points' k-th
    coordinates ``z_mk`` becomes ``z_mk (2 r_k - 1) + (1 - r_k)``, which is
    ``eq~(z_mk, r_k)``, and multiplies into the running vector. The result
    is the running vector's sum.

    The coordinates sit in one vector, one row per k. Each row is padded
    with zeros to a multiple of the padding unit, so that each row is a
    `view`. The padding entries of the running vector are zero, so they add
    nothing to the sum.
    """
    count = len(points)
    unit = FieldVector(field, 0).padding_unit
    stride = -(-count // unit) * unit
    pad = [field.zero] * (stride - count)
    total = FieldVector(field, list(coefficients) + pad)
    total.mul(FieldVector(field, list(values) + pad), out=total)
    coordinates = FieldVector(
        field, [x for k in range(len(r)) for x in [z[k] for z in points] + pad]
    )
    for k, r_k in enumerate(r):
        row = coordinates.view(k * stride, stride)
        row.scale(r_k + r_k - field.one, out=row)
        row.add(field.one - r_k, out=row)
        total.mul(row, out=total)
    return total.sum()


def _eq_at(a: list, b: list, one):
    """eq~(a, b) = prod_i (a_i b_i + (1 - a_i)(1 - b_i))."""
    out = one
    for x, y in zip(a, b, strict=True):
        out = out * (x * y + (one - x) * (one - y))
    return out


def _combination(words: list[Word], coefficients: list) -> Word:
    """``sum_c coefficients[c] * words[c]``, position by position, in the
    words' own form (a list of ring elements, or one vector)."""
    if isinstance(words[0], FieldVector):
        out = words[0].scale(coefficients[0])
        for word, coefficient in zip(words[1:], coefficients[1:], strict=True):
            out = out.fma(word, coefficient)
        return out
    out = [coefficients[0] * x for x in words[0]]
    for word, coefficient in zip(words[1:], coefficients[1:], strict=True):
        out = [y + coefficient * x for y, x in zip(out, word, strict=True)]
    return out


def _check_layer(
    code,
    label: str,
    level: int,
    root: bytes,
    answers,
    positions,
    size: int,
    salted: bool = False,
) -> Word:
    """Check one layer's answers to `positions` against the layer's `root`,
    and return the leaves they give as one word, in query order.

    `answers` is the `LayerAnswers` of a tree over one codeword at `level`,
    whose leaves are fibers of `size` symbols. Raises `Rejection` when it
    is malformed or the multiproof does not authenticate the leaves. With `salted`
    the tree's leaves are salted and the answers carry one salt per leaf;
    without it they carry none.
    """
    words = _checked_leaf_words(label, level, answers, 1)
    salts = answers.salts
    if not isinstance(salts, bytes) or len(salts) != (
        DIGEST_LEN * len(positions) if salted else 0
    ):
        raise Rejection(f"{label}: malformed salts at level {level}")
    try:
        block: Word = code.check_fibers(words[0], len(positions), size)
    except ValueError as error:
        raise Rejection(
            f"{label}: malformed leaves at level {level}: {error}"
        ) from error
    if not Merkle.verify_multiproof(
        root,
        _tree_depth(code, level, size),
        positions,
        answers.multiproof,
        code.leaf_digests(block, size),
        salts if salted else None,
    ):
        raise Rejection(f"{label}: Merkle multiproof rejected at level {level}")
    return block


def _tree_depth(code, level: int, size: int) -> int:
    """The depth of the tree over the level-`level` codeword of `code` with
    leaves of `size` symbols."""
    return ((code.n0 << level) // size).bit_length() - 1


def _checked_leaf_words(label: str, level: int, answers, count: int) -> tuple:
    """Check that `answers` is a `LayerAnswers` with `count` words of leaves
    and its multiproof as bytes, and return the words. Raises `Rejection`
    otherwise."""
    if (
        not isinstance(answers, LayerAnswers)
        or not isinstance(answers.leaves, tuple)
        or len(answers.leaves) != count
        or not isinstance(answers.multiproof, bytes)
    ):
        raise Rejection(f"{label}: malformed answers at level {level}")
    return answers.leaves


class _ProverRun:
    """The prover's half of one basefold evaluation run: the claim
    ``sum_b f(b) * eq~(z, b) == v`` proved against `word`, the level-d
    codeword of f's coefficients under the protocol's code.

    The run starts from `word` and does not hold a tree for it:
    `top_answer(positions)` returns the first layer's answers at the leaf
    indices `positions`, in whatever form the caller's commitment to `word`
    takes. Every later layer's codeword is committed here and published by
    its root -- or, with `commit_layer`, handed to
    ``await commit_layer(layer, step, word)``, which commits it as the
    caller's protocol does (the root then written after fold `step`), and
    `answers` is the caller's too. `fold` writes the rounds and the base
    table; `answers` builds the reply to the query positions, once the
    caller has drawn them.
    """

    def __init__(
        self,
        protocol: BasefoldEval,
        label: str,
        f: MLE,
        zs: list,
        word: Word,
        top_answer: Callable[[list[int]], Any],
        commit_layer: Callable[[int, int, Word], Awaitable[None]] | None = None,
    ) -> None:
        self.protocol = protocol
        self.label = label
        self.f = f
        self.zs = zs
        self.top_answer = top_answer
        self.commit_layer = commit_layer
        #: The codeword each layer starts from.
        self.words: list[Word] = [word]
        #: The trees of the layers after the first, in order (the first
        #: layer's answers come from `top_answer`).
        self.trees: list[Merkle] = []

    async def fold(self, iop) -> None:
        """The d interleaved rounds -- round message, challenge, the bind of
        both sumcheck tables and the fold of the codeword with that challenge,
        and the root of every codeword a layer starts from -- then the
        remaining kappa-variable table in the clear."""
        protocol, label = self.protocol, self.label
        shielded = protocol.has_shielded_messages
        scheme, code = protocol.scheme, protocol.code
        d = code.d
        schedule, levels = scheme.schedule, scheme.levels
        f = self.f
        word: Word = self.words[0]
        cur_f = f
        domain = f.ring if f.ring is not None else f.field
        cur_eq = MLE.eq(domain, self.zs, variables=f.variables)
        evals = None
        for s in range(d):
            var = cur_f.variables[0]
            if evals is None:
                evals = prod_round_evals([cur_f, cur_eq])
            iop.transcript.write(f"{label}/g{s}", evals, shielded=shielded)
            r = await iop.verifier.challenge(f"{label}/r{s}", domain)
            (cur_f, cur_eq), evals = prod_update_tables(
                [cur_f, cur_eq], var, r, [cur_f is not f, True]
            )
            word = code.fold(word, r, level=d - s)
            # Level 0 is the one the verifier re-encodes itself.
            if d - s - 1 in levels[1:-1]:
                self.words.append(word)
                layer = len(self.words) - 1
                if self.commit_layer is not None:
                    await self.commit_layer(layer, s + 1, word)
                else:
                    self.trees.append(scheme.merkle_commit(word, schedule[layer]))
                    iop.transcript.write(
                        f"{label}/pi{s + 1}", self.trees[-1].root, shielded=shielded
                    )
        # The base case: the entries of the remaining kappa-variable table,
        # in the clear (the verifier re-encodes its coefficients itself).
        iop.transcript.write(f"{label}/h0", table_message(cur_f), shielded=shielded)

    def answers(self, queries) -> tuple:
        """Answer `queries` on every layer. Return one entry per layer, first
        layer first: that layer's leaves at the positions the queries' walks
        visit (`BasefoldEval._walk`), with their multiproof. The
        first entry is what `top_answer` returns; the others are
        `LayerAnswers`."""
        protocol = self.protocol
        schedule, code = protocol.scheme.schedule, protocol.code
        walks = [protocol._walk(q) for q in queries]
        out = []
        for i, folds in enumerate(schedule):
            positions = [steps[i][0] for steps in walks]
            if i == 0:
                out.append(self.top_answer(positions))
            else:
                out.append(
                    _layer_answers(
                        code, self.words[i], self.trees[i - 1], positions, 1 << folds
                    )
                )
        return tuple(out)


class _VerifierRun:
    """The verifier's half of one basefold evaluation run: the claim
    ``sum_b f(b) * eq~(z, b) == value`` against a level-d codeword it cannot
    read.

    `top_check(answers, positions)` checks the first layer's answers to the
    queries, whose leaf indices are `positions`, against the caller's
    commitment to that codeword, and returns their leaves joined into one
    word (as `_check_layer` does for a single tree); it raises `Rejection`
    when they do not check. The later layers are committed by the run's
    own trees, whose roots it reads -- or, when the caller commits them,
    ``await read_root(step)`` reads the root written after fold `step`.
    `fold` reads the rounds and the base table, and `check` the answers to
    the query positions the caller drew. A caller that authenticates every
    layer's leaves itself passes no `top_check` and calls `check_folds` on
    them instead of `check`.
    """

    def __init__(
        self,
        protocol: BasefoldEval,
        label: str,
        zs: list,
        value,
        top_check: Callable[[Any, list[int]], Word] | None,
        read_root: Callable[[int], Awaitable[bytes]] | None = None,
    ) -> None:
        self.protocol = protocol
        self.label = label
        self.zs = zs
        self.value = value
        self.top_check = top_check
        self.read_root = read_root
        #: The roots of the layers after the first, in order.
        self.roots: list[bytes] = []
        #: The round challenges.
        self.rs: list = []
        #: The level-0 codeword, which the verifier computes itself.
        self.word0: Word = None

    async def fold(self, iop, verifier: Verifier, domain) -> None:
        """Reads the d rounds -- each round message checked against the
        running claim -- and the roots, then the base table, which must
        satisfy the final claim; computes the level-0 codeword from it. The
        round challenges are drawn in `domain`, the ring or field of the
        committed table's coefficients."""
        protocol, label = self.protocol, self.label
        shielded = protocol.has_shielded_messages
        code = protocol.code
        d = code.d
        levels = protocol.scheme.levels
        # The root written after the fold that ends a layer is the next
        # layer's (label pi_k carries the codeword at level d - k).
        claim = self.value
        for s in range(d):
            evals = await iop.transcript.read(
                f"{label}/g{s}", MessageSpace.elements(domain, 3), shielded=shielded
            )
            if not (evals[0] + evals[1] == claim):
                raise Rejection(f"{label} round {s}: g(0) + g(1) != claim")
            r = await verifier.challenge(f"{label}/r{s}", domain)
            self.rs.append(r)
            claim = interpolate_evals(evals, r)
            if d - s - 1 in levels[1:-1]:
                if self.read_root is not None:
                    self.roots.append(await self.read_root(s + 1))
                else:
                    self.roots.append(
                        await iop.transcript.read(
                            f"{label}/pi{s + 1}",
                            MessageSpace.byte_string(DIGEST_LEN),
                            shielded=shielded,
                        )
                    )

        # The base table is read as its entries and built over variables of
        # the verifier's own: only their positions matter below.
        entries = await iop.transcript.read(
            f"{label}/h0",
            MessageSpace.table_entries(domain, code.k0),
            shielded=shielded,
        )
        variables = [
            MLE_Variable(f"basefold/base{i}") for i in range(code.k0.bit_length() - 1)
        ]
        if isinstance(domain, Field):
            h0 = table_from_message(entries, variables, domain)
        else:
            h0 = MLE(ring=domain, variables=variables, evaluations=list(entries))

        # Base sumcheck check: sum_b h0(b) * eq~(z, (r, b)) == claim, with
        # eq~ factored into the bound-variable scalar and the tail table
        # (built over h0's own variables — the pairing with z is positional).
        one = _one(domain)
        eq_factor = one
        for z, r in zip(self.zs[:d], self.rs, strict=True):
            eq_factor = eq_factor * (z * r + (one - z) * (one - r))
        eq_tail = MLE.eq(domain, self.zs[d:], variables=h0.variables)
        base = Statement(
            Relation_SumProd(),
            oracles=[TableOracle(h0), TableOracle(eq_tail.scale(eq_factor))],
            value=claim,
        )
        if not base.check():
            raise Rejection(f"{label}: base table does not match the claim")

        # The level-0 codeword is computed, not received, so it is a codeword
        # by construction and needs no tree — it terminates every query walk.
        self.word0 = code.encode(h0.to_coefficients().table)

    def check(self, queries, answers) -> None:
        """Checks the answers to `queries`: every layer's leaves against its
        commitment (the first layer's with `top_check`, the later layers'
        against the run's roots), then each query's walk (`check_folds`)."""
        protocol, label = self.protocol, self.label
        schedule, levels = protocol.scheme.schedule, protocol.scheme.levels
        if self.top_check is None:
            raise RuntimeError(f"{label}: no top_check for the first layer")
        if not isinstance(answers, tuple) or len(answers) != len(schedule):
            raise Rejection(f"{label}: answers for the wrong number of layers")
        walks = [protocol._walk(q) for q in queries]
        blocks = []
        for i, folds in enumerate(schedule):
            positions = [steps[i][0] for steps in walks]
            layer = answers[i]
            if i == 0:
                blocks.append(self.top_check(layer, positions))
            else:
                blocks.append(
                    _check_layer(
                        protocol.code,
                        label,
                        levels[i],
                        self.roots[i - 1],
                        layer,
                        positions,
                        1 << folds,
                    )
                )
        self.check_folds(queries, blocks)

    def check_folds(self, queries, blocks: list[Word]) -> None:
        """Checks each query's walk through layers whose leaves are already
        authenticated: ``blocks[i]`` holds layer i's leaves at the queries'
        positions, joined into one word in query order (as `_check_layer`
        returns them). The value refolded from one layer's leaf must
        reappear in the next layer's leaf, and at the end in the level-0
        codeword."""
        protocol, label = self.protocol, self.label
        code = protocol.code
        d = code.d
        schedule, levels = protocol.scheme.schedule, protocol.scheme.levels
        walks = [protocol._walk(q) for q in queries]

        # Every query visits the same layers in the same order, so step `i` is
        # one layer for all of them, and a layer's leaves are checked together:
        # one word, refolded by whole-word operations.
        carried = None  # per query, the value refolded from the layer above
        for i, folds in enumerate(schedule):
            level, size = levels[i], 1 << folds
            positions = [steps[i][0] for steps in walks]
            block = blocks[i]
            # The value refolded from the layer above must reappear in this
            # layer's leaf, at the offset the walk gives.
            if carried is not None:
                inside = _gather(
                    block, [k * size + steps[i][1] for k, steps in enumerate(walks)]
                )
                if not (inside == carried):
                    raise Rejection(f"{label}: fold check failed at level {level}")
            first = d - level  # the index of this layer's first fold
            carried = code.fold_fibers(
                block, self.rs[first : first + folds], level, positions
            )
        # The last layer lands in the level-0 codeword the verifier built.
        if not (_gather(self.word0, [steps[-1][0] for steps in walks]) == carried):
            raise Rejection(f"{label}: fold check failed at level 0")
