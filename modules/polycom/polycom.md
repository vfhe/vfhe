<!-- SPDX-FileCopyrightText: 2026 The vfhe authors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# vfhe.polycom — design notes

> **Under development.** The code these notes describe is largely verified by
> the test suite, but the notes themselves have not been reviewed yet and may
> be inaccurate or out of date.

How the module is derived from the polynomial-commitment literature.
Bracketed keys refer to the [bibliography](#bibliography); the PIOP
machinery this module builds on is documented in `modules/piop/piop.md`.

## 1. Scope

`vfhe.polycom` holds polynomial commitment schemes for the multilinear
oracles of `vfhe.piop`. The first scheme is **basefold** [ZCF24] over
`R_q = Z_q[X]/(X^N + 1)` or over a finite field: a code-based commitment
whose evaluation proof is a sumcheck interleaved with codeword folds. The
scheme and protocol are written once against the code's interface; the two
codes (`FoldableRS` over `R_q`, `FieldFoldableRS` over a field, §2) carry
everything representation-specific.
The second scheme is **WHIR** [ACFY24b], over a field with roots of unity
(§6).

The module follows the standard four-algorithm PCS syntax
[ZCF24, Def. 8; BFS20]: `Basefold` is the scheme, `Basefold.commit` and
`Basefold.open` its algorithms, and `BasefoldEval` the Eval protocol — an
argument for the relation
`R_Eval = {[(C, z, y); f] : f(z) = y and C opens to f}`, which is exactly
piop's `Relation_Eval` with its optional `commitment` field set (the
commitment is just the oracle's compiled form [ZCF24, §4], so there is no
separate "open" relation; witness `f`). **Committing and evaluating are separate moments**: `commit(f)` runs
whenever the polynomial exists — possibly long before any IOP, and once
per polynomial however many evaluation claims follow — and the commitment
is *instance* data: it rides on statements (Fiat-Shamir binds it through
`sigma_0 = rho(x)`), never on the per-execution transcript. The prover's
opening — the polynomial and what commit precomputed for it — is stored
under the commitment in `prover.witnesses` (piop's witness map, keyed by
the commitment). This is
the structure of [ZCF24, Protocol 4] ("public input: oracle
`pi_f := Enc_d(f)`"), of the Marlin compiler [CHMMVW20] ("commit to
oracles, then open query answers" — with index commitments produced in an
offline phase and reused across proofs), and of the `commit -> (Commitment,
ProverData)` shape of PCS implementations (arkworks' poly-commit, plonky3's
`Pcs`).

Codewords are committed by **Merkle root** (`vfhe.crypto.Merkle`, BLAKE3):
the RO-model instantiation of [ZCF24] §4's ideal oracle via the BCS
compiler [BCS16]. So `commit` returns `(BasefoldCommitment, BasefoldOpening)`
— a root, and the prover data (the codeword and its tree) that every later
evaluation proof reuses. Two consequences worth stating:

- The commitment is **succinct**: one digest, whatever `n_d` is — no
  oracle-discipline convention needed to keep the verifier from reading the
  codeword it cannot have.
- Binding is **computational** (collision resistance) layered on the
  code-distance argument, where the oracle-model version is
  information-theoretic; [ZCF24, Thm. 4] reduces one to the other. The
  `soundness_error` methods still report only the information-theoretic
  part, and say so.

**Layer schedules.** `Basefold(code, schedule)` groups the `d` folds into
layers of `schedule[i]` folds, positive counts summing to `d`. Only the
codeword a layer starts from is committed, and its tree's leaves are the
fibers of `2^schedule[i]` adjacent symbols: every fold sends pair
`(2i, 2i + 1)` to position `i`, so the symbols that `s` folds reduce to
position `j` are the contiguous block `[j 2^s, (j + 1) 2^s)`. A query opens
one fiber per layer; the verifier refolds it with the layer's challenges
(`fold_fibers`) and finds the result in the next layer's fiber, at offset
`j mod 2^s` of leaf `j >> s`, or in the level-0 codeword at the end. The
default `[1] * d` is the scheme with every folded codeword committed over
pair leaves. The codewords inside a layer are not committed, so the [ZCF24]
soundness theorem, stated for the default schedule, does not cover the
others; `soundness_error` returns the same expression for every schedule.

Fiat-Shamir needs nothing from this module: `fs.FS_Verifier`
(piop.md §5) derives `challenge` and `challenge_bits` from the transcript
chain and seeds it with σ₀ = ρ(x), which binds the commitment because the
commitment is a statement field. No message below changes — the same
`BasefoldEval` runs interactively under `iop.run` and non-interactively
under `iop.prove` / `iop.verify`: the prover alone emits a `Proof`, and a
separate IOP holding no witnesses, codewords or trees checks it — the
BCS-compiled argument [BCS16] (piop.md §5).

## 2. The foldable code (`code.py`, `field_code.py`, `c/src/rscode_*.c`)

Basefold commits with a family of **foldable linear codes** [ZCF24,
Def. 5]: from a base `[n0, k0]` code `C_0` and, per level, two diagonal
twist vectors `T_l`, `T'_l` with `T_l[j] != T'_l[j]`, the level-`l` code
`C_l` (dimension `k0·2^l`, length `n0·2^l`) encodes `m` from the codewords
of its two halves. As in the paper's random foldable code, **`T'_l = -T_l`**
with `T_l` nonzero: one table serves both positions, the fold's divisor is
`2·T_l[j]`, and the general `T'` buys nothing the distance argument uses.
In vfhe's indexing — the message split into its even and odd entries `m_e`,
`m_o`, and the two twisted copies *adjacent* rather than half a codeword
apart as in the paper (see the conventions below):

```text
Enc_l(m)[2j]   = Enc_{l-1}(m_e)[j] + T_l[j] · Enc_{l-1}(m_o)[j]
Enc_l(m)[2j+1] = Enc_{l-1}(m_e)[j] - T_l[j] · Enc_{l-1}(m_o)[j]
```

so a codeword of `m` folds, pair by pair and with only the table known,
into a codeword of `m_e + r·m_o` for any challenge `r`:

```text
b[j]   = (pi[2j] - pi[2j+1]) / (2·T_l[j])
pi'[j] = pi[2j+1] + b[j]·T_l[j] + b[j]·r
```

Since `b[j]·T_l[j] = (pi[2j] - pi[2j+1]) / 2`, the same fold is

```text
pi'[j] = pi[2j+1] + (pi[2j] - pi[2j+1]) · (r / (2·T_l[j]) + 1/2)
```

which reads only the `1/(2T)` table and costs two products per pair; the
field code folds this way (`FieldVector.fold_twisted`, one call per level,
and per query level in `fold_pairs` / `fold_fibers`). Over a ring the
products by `T` and by `1/2` are both per-prime scalar multiplies, so the
ring code keeps the first form.

Both codes hold `T` (`twists`; `twists_odd` is `-T`, derived on request)
and the fold's `1/(2T)`, the latter inverted in **one batch per level by
Montgomery's trick** (`FieldVector.inverse`, a C kernel on the extension
family; `code.batch_inverse` per prime over a ring) rather than an
exponentiation per entry; `fold_pair` is the scalar form and `fold` the
whole-codeword form (a loop over a ring).

The family is instantiated in one of two ways, chosen by the constructor's
`instantiation=`:

- **`"general"`, the default — [ZCF24]'s random foldable code.** `T_l` is
  drawn, per level, from the code's `seed` (a public parameter,
  `DEFAULT_SEED` unless named; two parties building the code from the same
  arguments hold the same code), through the library's seeded samplers
  (`FieldVector.sample_random`, `crypto.seeded`), and resampled under a
  fresh derived seed until no entry is zero (`diag(T) ∈ (F^×)^n`, the
  paper's condition). The base code is a
  Reed-Solomon code on `n0` points, which is what the distance argument
  needs (below) — and one code with **two encoders**: a negacyclic NTT
  where the field has a root of unity of order `2·n0` in `F_p` (over an
  extension field arith's batched `ExtensionFieldNTT`, when `2·n0 | p - 1`;
  over a ring the `rs_*` kernels when `n0 | N/split_degree`), a Vandermonde
  product on `n0` seeded distinct points otherwise. `root_field="field"`
  lets an extension field's base transform take its root in the extension
  when `F_p` has none -- a transform whose butterflies are extension
  products, about three times slower; off by default, since it only
  matters for a prime short of 2-adicity and a Vandermonde base serves
  there too. Above the base there is no transform at
  all, so **any codeword length is served on any field** — Basefold's
  field-agnosticism. Over an extension field the encoder is `O(n log n)`
  in whole-vector passes: the `2^l` base messages of a level-`l` message
  are one batched transform (the zero-padded message *is* the batch in the
  plan's interleaved layout, `plan.pack` / `plan.unpack` do the transposes),
  and every level above is one `FieldVector.lift_twisted` over all of
  that level's codewords at once (laid end to end, even half-messages'
  codewords first; the level's table is read cyclically over them, the
  product `b·T` formed once per pair, and the passes alternate between
  two buffers). Over a ring it is the recursion, on lists.

  **Where the twists live** is a second choice, `twist_field`: the whole
  field (the default), or its prime subfield `F_p` (``"prime"``). With
  prime-subfield twists every lift and fold multiplies plane-wise -- `d`
  prime-field products per element, the transform's own arithmetic, in
  place of a full extension product -- and the distance bound below runs
  on `log2 p` bits instead of `log2 p^d`, which is more queries for the
  same soundness (about 1.8x at a 48-bit `p` and `d = 4`). The tables are
  vectors over `F_p` (`twists_domain`), which the field vector's `mul`,
  `fma`, `fold_twisted` and `lift_twisted` take as tables; the message and
  the codeword stay in `F_(p^d)`, and [ZCF24, Rmk. 1] is what carries the
  `F_p` bound to the extension message space.

  **Over a ring** the same choice is `FoldableRS(..., twist_field=)`:
  ``"prime"`` gives the per-prime integer tables of §2's interleaved code,
  and with ``"field"``, the default on a ring whose split degree is above 1,
  the twists live in the residue fields
  `R_q/P = F_(p^d)` of the ring's primes, which is what a ring that splits
  only partially is for -- its primes are small, and `p^d` is the field the
  soundness needs. Such a code is defined by one `FieldFoldableRS` per
  prime over its residue field (`residue_codes`, full-field twists, tables
  from a seed derived from the code's and the prime), and a ring codeword
  is the element-wise CRT lift of theirs: its CRT components at a prime
  (`RNSRing.crt_components`) are that prime's codewords of the message's
  components. `encode` runs each prime's code on all `N/d` components at
  once (`encode_batch`, on the components laid out element-major), `fold`
  folds each component with the same component of the challenge
  (`fold_batch`), and the verifier's pair and fiber folds go through the
  components the same way. A twist multiply costs an `F_(p^d)` product, `d`
  prime-field products per coefficient where an integer twist costs one;
  the distance bound runs on `d·log2 p` bits. At 30-bit primes and `d = 4`
  that is the difference between a bound of 0.52 and 0.80 at
  `k_d = 2^20, c = 8, k0 = 256` -- about 96 against 44 queries for 100
  bits from the proximity term. The base code stays in `F_p` either way:
  each residue code's base transform has its root in `F_p` (`root_field`
  ``"prime"``), which exists when `n0 <= N/d`. On an unsplit ring the
  residue fields are the `F_p`, the two choices give the same distance, and
  the default is ``"prime"``.
- **`"rs"` — every level a Reed-Solomon code on roots of unity**, the FRI
  folding structure [BBHR18], with one transform per level from the same
  providers. With `psi` the `2n`-th root of unity `ntt_new_plan` picks,
  position `p` of a length-`n` codeword holds `P(psi^(2·brv(p)+1))` (the
  transform is CT_NR, natural in, bit-reversed out), so the adjacent pairs
  are `(P(x_i), P(-x_i))` for `x_i = psi^(2·brv(i)+1)` and the table is
  `T = x`: the same fold, on a structured rather than a random `T`. The
  levels share a
  root tower, `psi_{n/2} = psi_n^2`: `ntt_new_plan` finds its root as
  `g^((q-1)/2n)` for the smallest quadratic non-residue `g`, a condition
  independent of `n`, so the squared fold points are exactly the
  half-length code's points (`test_rs_root_orders_and_level_consistency`
  pins it). Deterministic, faster (a transform per level in C), and with
  the exact distance `1 - 1/c + 1/n_d`; it needs `2·n_d | p - 1` (over a
  ring `n_d | N/split_degree`), which is the restriction the default
  removes. [ZCF24, App. E] shows Reed-Solomon codes are themselves foldable
  codes, so this is a legitimate member of the family — what differs is the
  distance argument, not the fold.

**Distance** (`relative_distance(security_bits, bound)`, the `Delta` that
bounds the proximity parameter `delta` of `BasefoldEval.soundness_error`): for the option, the exact Reed-Solomon
value at the longest level. For the general code, a probabilistic lower
bound over the choice of twists (`foldable_relative_distance`), of the
shape [ZCF24, Thm. 2] gives it — `t_0 = k_0`, `t_i = 2·t_{i-1} + l_i`,
`distance >= 1 - t_d/n_d` with probability at least `1 - d·2^-lambda` —
where `l_i` bounds the zeros level `i` may add. **The default is
[CCCFGS26]'s tightening** of that theorem (its appendix on BaseFold),
proven for exactly this code (`T' = -T`, `diag(T)` uniform in `F^×`, an MDS
base):

```text
l_i = (lambda + 2·t_{i-1}·(1 + log2(|F|/(|F|-1))) + 0.585·n_i) / (log2(|F|-1) - 1)
```

against [ZCF24]'s `l_i = (2(i-1)·log2 n_0 + lambda + 2.002·t_{i-1} + 0.6·n_i) /
(log2|F| - 1.001)`, reachable as `bound="zcf24"` and checked against that
paper's Table 1. The tightening drops the `2(i-1)·log2 n_0` term and
sharpens `0.6` to `0.585` (`log2(9/4)/2`), and it is stated for any field
with more than three elements where [ZCF24]'s form assumes `|F| >= 2^10`;
it is never smaller, and the gain is where the field is small relative to
the depth (about two percentage points of distance, and eight fewer
queries at 128 bits, for `log2|F| = 61` and `d = 20`; nothing measurable
over a 180-bit residue field). It is the default because it is the better
bound for the code the library actually builds, and because the library's
own soundness parameters should not quote a looser number than its authors
have proven.

`t_0 = k_0` is the base code's distance as an MDS code, which is why the
base stays Reed-Solomon whichever encoder produces it. `|F|` is the field
the twists are drawn from — `twists_domain` over `FieldFoldableRS` (the
whole extension field, or `F_p` with `twist_field="prime"`), the smallest
residue field over `FoldableRS` (the bound is per RNS-prime component). The value is 0 where the theorem gives
nothing (a rate-one code, or too few field bits for the depth).

**Codes of smaller depth.** Level `l` of a foldable code is defined by the
levels below it and level `l`'s twists, and the twists of level `l` are drawn
from the seed, `l` and `n_l` alone (the base points from the seed and `n0`, a
transform's root from its length). So the depth-`d'` code with the same seed,
`k0`, `c` and options is the first `d' + 1` levels of a depth-`d` one, and
`truncated(d')` returns it sharing their tables, transforms and plans (a ring
code's plans stay owned, and freed, by the code that built them).
`BasefoldMessages.from_code` builds one scheme per table size this way.

Three conventions to keep in mind:

- **Message split is even/odd (LSB), not halves.** The message is the
  monomial-basis coefficient vector of the MLE in LSB-first index order
  (`MLE.to_coefficients`), and `P_even/P_odd` are the even/odd
  coefficient subsequences — so folding the codeword binds the *first*
  variable of the MLE, exactly the round variable of the piop sumcheck
  kernels (which pair table entries `(2i, 2i+1)`). [ZCF24] splits the
  message into contiguous halves (MSB) and puts the twisted copies half a
  codeword apart; the two are relabelings of the same family ([ZCF24,
  Def. 5] is stated up to row permutation), and this choice is what lets
  basefold share round machinery with `vfhe.piop.sumcheck`.
- **Everything is per RNS prime** over a ring. The code acts on vectors of
  ring elements coefficient-slot-wise and per RNS prime (an interleaved
  code), so each (prime, coefficient slot) pair carries an independent
  codeword over `Z_p`: the kernels read `coeffs[i][j]` directly (hence
  every entry must be in the same — RNS/NTT — representation, which the
  kernel paths normalize first), roots and twists are per-prime integers
  applied through `Polynomial * list`, and the fold's `1/(2T)` are
  per-prime modular inverses — no ring inversions.
- **The Merkle leaf is the adjacent pair** `(2i, 2i+1)`, the unit the fold
  reads (§3). Only the `"rs"` option makes it a `(P(x), P(-x))` pair; in
  general the two entries are two twisted copies with nothing to do with
  negation.

**The field code** (`field_code.py`) is the same construction over a
finite field, with the same interface: a codeword is one
`vfhe.arith.FieldVector`, the tables are held as vectors (and as lists of
elements on request), `fold` is one kernel call and the encoder the
whole-vector passes above. Merkle leaves come from the vector's own
windowed digest (`hash_elements(group=2, stride=2)`), and the verifier
recomputes a leaf as the digest of the two-element vector.

The base transform (and, for the option, every level's) sits behind a
provider the field selects; both providers share arith's basis and output
order, so everything above them is written once.

- `_ExtensionTransforms` serves an `ExtensionField` `F_p[x]/(x^d - w)`
  through the `rs_field_*` kernels (`c/src/rscode_field.c`), which run
  arith's NTT over the field's prime once per coefficient plane. The
  evaluation points lie in `F_p`, so encoding is `F_p`-linear and the
  extension structure never enters: the base is an RS code over `F_(p^d)`
  with points in `F_p`.
- `_PseudoMersenneTransforms` serves a `PseudoMersenneField` through
  arith's own `PseudoMersenneNTT` (`field.ntt_plan(n)`, memoized there),
  which transforms the vector whole. Encoding is the forward transform of
  the message zero-padded to the codeword length, decoding the inverse plus
  a zero check on what the truncation cuts off.

`decode` is the encoder's other half: the recursion inverted down to the
base, then the base's inverse transform plus the degree check — or, on a
Vandermonde base, interpolation from the first `k0` positions plus a
re-encoding check — deciding whether a vector is in the code. The
evaluation protocol does not need it — the verifier *computes* the level-0
codeword rather than decoding one — but it is the natural round-trip test
for the encoder and a ready-made proximity check.

Soundness over the ring reduces to the per-prime components: the sumcheck
side samples challenges from the exceptional set as in the piop module
([GNS23]; [CCCFGS25]), and the code side is a foldable code over each
residue field.

**The residue code of a ring code** (`FieldFoldableRS.residue_code(code,
index)`) makes that last statement an object. For a ring code with
full-field twists it is the code the ring code was built from
(`code.residue_codes[index]`); for one with integer twists it is built as
follows. For the prime
`p = ring.primes[index]`, let `P_s = (p, X^d - w_s)` be the maximal ideals
of `R_q` containing p and `R_q/P_0` the residue field
`ring.residue_field(index)`. The ring code applies the same `F_p`-linear maps
to every coordinate of its symbols (its twists and base points at p are
integers mod p), and the CRT components at p (`ring.crt_components`) are ring
homomorphisms onto `R_q/P_0` that fix `F_p`. So component s of
`code.encode(m)` is the encoding of component s of m under a code over
`R_q/P_0` with the same tables, read over the prime subfield
(`twist_field="prime"`), and folding commutes with taking components. That
code is the residue code: same instantiation and parameters, base encoded by
the field's transform when it evaluates at the ring code's points (the
roots agree, since both pick them by the same rule) and by a Vandermonde
product on those points otherwise.

## 3. The scheme and its evaluation protocol (`basefold.py`)

`Basefold.commit(f)` encodes `f`'s coefficient vector once, builds its
Merkle tree, and returns the root as the `BasefoldCommitment` (with the
committed variables, whose order is the canonical order of evaluation
points) plus a `BasefoldOpening` — the polynomial, the codeword and the
tree — for `prover.witnesses[commitment]`. It also records the public
oracle -> commitment association in `scheme.commitments` (and the opening
in the prover-side `scheme.openings`, from which `BasefoldEval` backfills
`prover.witnesses` so pipelines need no manual installation).
`Basefold.open` is the Open algorithm of [ZCF24, Def. 8]: re-encode,
rebuild the tree (`Basefold.merkle_commit`), compare roots — as binding as
the hash is collision-resistant. A commitment-only `Relation_Eval` has no
witness-free decider (`check` raises), so such claims are always
discharged by the registered Eval protocol, never left terminal.

**Leaves are adjacent pairs, not single positions.** The fold reads a
pair (§2), so committing one leaf per pair makes a single path
authenticate both operands of a fold check — [ZCF24, Remark 9]'s packed
leaves, standard in FRI deployments — which halves both the number of paths
and the tree height.

`BasefoldEval` is that protocol: register
`iop.register(Relation_Eval, BasefoldEval(scheme, rep))` and every
evaluation claim on an oracle committed under `scheme` (the
`CommittedOracle` that `scheme.commit` returns, which carries the scheme)
is proved against the commitment that oracle carries. The registry keys
the protocol by its scheme, so one IOP can hold several schemes -- other
codes, or other PCSs -- each protocol receiving the claims on the oracles
committed under its own scheme. It is a *bundle*
protocol (`batching = True`, piop.md §5) whose `bundle_key` is its scheme:
the driver parks the claims on every oracle committed under the scheme
until no other frontier statement can produce another, then hands them over
together, in path order. A bundle of one claim is opened by the run below;
a bundle of several by the batched opening that follows it. For
a claim on `n` variables with a depth-`d` code (`k_d = 2^n`, `kappa = n - d`
base variables):

1. **d interleaved rounds** (round `s`): the prover sends the degree-2
   round message of the product sumcheck `sum_b f(b)·eq~(z, b) == v` —
   the same wire format, round kernel (`SumcheckProd.prod_round_evals`,
   which decides native vs pure Python itself) and Lagrange interpolation
   (`interpolate_evals`) as `SumcheckProd` — the challenge `r_s` is drawn,
   both sumcheck tables are folded by MLE evaluation, and the codeword
   (starting from the *committed* one — no re-encoding at eval time) is
   folded with the *same* `r_s`. The folded codeword is published as a
   **root** (`pi_{s+1}`), for every level down to 1: `log n` trees per
   opening, as [ZCF24] notes for BaseFold/FRI.
2. **Base case**: the prover sends the remaining `kappa`-variable table
   `h0` in the clear. The verifier checks the final sumcheck claim as a
   `Relation_SumProd` decider over `h0` and its own eq~ tail table (scaled
   by the bound-variable eq~ factor), and computes the level-0 codeword
   `Enc_0(coefficients(h0))` itself — a codeword by construction, held in
   full, and therefore needing no tree.
3. **Query phase** — the one place committing the codewords changes the
   message flow: the verifier cannot read a committed vector, so the
   positions come from a *published* bit-string challenge
   (`Verifier.challenge_bits`, drawn after `h0`), which both parties expand
   identically with `BasefoldEval.query_positions` — the raw coins are the
   verifier's, their shape is the protocol's; under Fiat-Shamir the coins
   are derived from the transcript chain (piop.md §5), changing nothing in
   the expansion. The expansion hashes the seed
   in counter mode (BLAKE3, the tree's own hash; the ranges are powers of
   two, so masking is unbiased) and **rejection-samples the positions so
   their projections to the level-0 codeword are pairwise distinct**: two
   queries meeting at the bottom would rerun the same final fold check, so
   sampling with replacement buys less soundness than its `rep` claims.
   That in turn bounds the parameters — the distinct projections live in
   the level-0 codeword the verifier holds in full, so `rep < n_0`
   (checked at construction). The prover answers each position with the
   pair and its path at every level from d down to 1; the verifier checks
   each path against that level's root, folds the authenticated pair, and
   requires the result to reappear one level down — at offset `j & 1` of
   the pair the walk moves to, or, at the bottom, in the level-0 codeword
   it built itself. The walk `j -> j // 2` is forced rather than chosen:
   with only authenticated pairs the verifier must reuse the value it just
   derived, which is what chains the levels into a proximity test instead
   of d independent checks.

The verifier's round work is O(1) ring operations plus the O(2^kappa +
rep·d) base and query work; it never touches the opening `f`. The
soundness error is `2d/(gamma^3·|A|) + (1 - delta + gamma·d)^rep` for
admissible `(gamma, delta)` [ZCF24], with `|A|` the per-prime residue field
size (`BasefoldEval.soundness_error`).

**Parameters for a target soundness** (`parameters.py`,
`basefold_parameters`). As [CCCFGS26] states [ZCF24]'s theorem, `(gamma,
delta)` is admissible when `delta < J_gamma(J_gamma(Delta))` and
`3·delta - d·gamma < Delta`, with `J_gamma(x) = 1 - sqrt(1 - x·(1 - gamma))`
and `Delta` the code's relative distance (`relative_distance`): `delta` is a
proximity parameter, about a third of the distance, not the distance.
`basefold_parameters` is [CCCFGS26]'s estimator on the library's bounds: for
every `k0 = 2^i` up to `max_k0` and inverse rate `c` in `inverse_rates`
(`2^8` and `{2, 4}` by default, the estimator's space), `Delta` from
`foldable_relative_distance` on the field the twists come from, `gamma` just
above the value that spends the whole budget on `2d/(gamma^3·|A|)`, the
largest admissible `delta`, and the fewest queries below `n0` for which the
expression above is at most `2^-lambda`; the candidate with the smallest
opening wins, counted as the messages the default schedule sends. At
`lambda = 128` it gives the estimator's `k0 = 2^8`, `n0 = 2^10` and its query
counts for 11 to 24 variables over 180- and 260-bit fields. Over `R_q` the
twist field decides the distance: integer twists (`twist_field="prime"`)
run the bound on `log2 p` bits and need about a quarter more queries than
twists in the residue fields (`"field"`, `log2 p^d` bits, the default on a
split ring) at 45-bit primes and `d = 4`.

Every challenge of `BasefoldEval` is drawn in its scheme's ring or field
(`BasefoldEval.domain`), not in the IOP's domain, so an IOP over a field
can open claims committed with ring Basefold, and the other way round.

`BasefoldMessages` is the `piop.OracleMessages` of the compiled model: a
protocol that sends a table commits it, under the scheme of the table's
size among those it was built with, and sends the root; the verifier names
the `CommittedOracle`. The caller registers each scheme's `BasefoldEval`.
With hiding schemes (§5) it also serves zero-knowledge runs.

**The batched opening** [CCCFGS26, §7, Figs. 3-4] opens `M > 1` claims
`f_{c(m)}(z_m) = y_m` on `C` distinct polynomials committed under the scheme:

1. *Common point* (Fig. 3, the HyperPlonk reduction [CBBZ23]): the verifier
   draws `s`, and a sumcheck over the `l` variables proves
   `sum_b h(b) = sum_m s^m y_m` for `h(b) = sum_m s^m eq~(z_m, b) f_{c(m)}(b)`,
   with the same round kernel as the run (`prod_round_evals`, one product
   per polynomial: the `eq~` tables of the claims on one polynomial are
   summed first). It ends at a point `r`; the prover sends `q_c = f_c(r)`,
   and the verifier checks the last round against
   `sum_m s^m eq~(z_m, r) q_{c(m)}`. When all the `z_m` are one point the
   step is skipped (`r = z`, `q_c` the claimed value, and two claims on one
   polynomial must agree).
2. *Common-point opening* (Fig. 4): the verifier draws `alpha` (when
   `C > 1`), and the run above proves `u(r) = sum_c alpha^c q_c` for
   `u = sum_c alpha^c f_c` on the codeword `sum_c alpha^c pi_c` -- the
   code is linear, over `R_q` too: a ring multiplication acts inside a
   symbol and the code across symbols. A query on the first layer is
   answered by each commitment's leaf and path; the verifier authenticates
   each against its root and combines the leaves with the same `alpha`s.
   Every later layer is `u`'s own.

The run is written once for both cases: `_ProverRun` / `_VerifierRun` take
the top codeword and a *first-layer source* -- how a query on the first
layer is answered and checked -- and the caller draws the query challenge
between their fold and query phases, so several runs could share one. The
batching adds `(2l + M - 1)/|A|` and `(C - 1)/|A|` to the soundness error
(`soundness_error(..., claims=M, polynomials=C)`).

**BatchFold** [CCCFGS26, §7] (`batchfold.py`, `BatchFoldEval`) is a second
Eval protocol for the same ring commitments: it proves claims on `R_q`
polynomials by basefold runs over the residue fields instead of over
`R_q`. At the prime `p_i`, the CRT components (`RNSRing.crt_components`)
map an element of `R_q` to `k = N/split_degree` elements of the field
`F_i = RNSRing.residue_field(i)`, which has `p_i^split_degree` elements,
and they are ring homomorphisms. So `f(z) = y` holds
exactly when `f_{i,s}(z_{i,s}) = y_{i,s}` for every prime `i` and slot
`s < k`, where `f_{i,s}` is the polynomial over `F_i` whose table is
component `s` of `f`'s table. At each prime, the `kM` component claims on
the `kC` component polynomials go through the two steps above, over `F_i`:
the common-point sumcheck (skipped when every component of every point is
one point, e.g. integer points, at every prime), then the combination
`u_i = sum_{c,s} alpha^(ck+s) f_{c,s}`, proved by one run over the residue
code at `p_i` (`FieldFoldableRS.residue_code`, §2). The residue code's
codewords are the components of the ring code's, so `u_i`'s codeword is the
same combination of the components of the committed ring codewords, and no
other commitment is made.

The `L` primes of `q` run in lockstep, as the sub-protocols of one
AND-composition (`IOP.and_composition`, piop.md §5): in each round every
prime sends its message, then one challenge serves them all. It is an
exceptional element of `R_q` (`Ring.random_exceptional`): its CRT
components at every prime are all one element with integer coefficients
below the smallest prime, and each prime reads it as that element of `F_i`
(`Field.random_exceptional(seed, bound=min p_i)`, no ring arithmetic).
Points made of such elements, which is what sumchecks over `R_q` produce,
are one point in every slot. Then the common-point sumcheck is skipped when
the claims share their point, and otherwise its prover runs on one combined
table per polynomial, `F_c = sum_s sigma^s f_{c,s}`
(`RNSRing.crt_linear_combination`), instead of `k`: with `z_{m,s} = z_m`,
`h(b) = sum_m sigma^(mk) eq~(z_m, b) F_{c(m)}(b)`, the same round messages
from `k` times less work. The values `f_{c,s}(r)` it sends at the end come
from the component tables bound to `r`. After the last round, the
primes answer one set of query positions: a query's first layer is answered
once, by the ring leaves, which the verifier authenticates against the ring
roots and maps to the leaves of every `u_i`. Each later layer is committed
once for all primes, which lockstep makes possible -- every prime reaches
it at the same moment: one Merkle tree whose leaf `j` hashes every prime's
leaf digest `j` together (`vfhe.crypto.join_digests`), built through
`IOP.batched_call` and its root written once, so a query answers the layer
with every prime's fiber and a single path, `L` times fewer paths than one
tree per prime. The sumcheck's tables are taken element-major (component
`s` of entry `b` at `b·k + s`), so a round over all `kC` tables is one
whole-vector split and fold with block `k`. The combinations -- `u_i`'s
table and codeword, and the verifier's first-layer leaves -- never form the
components: `RNSRing.crt_linear_combination` folds the component maps and
the coefficients into one table per polynomial and output coefficient, and
each output coefficient is then an inner product with the elements'
mul-domain words -- the precomputation [ACGS24] gives for a linear
combination of slots (App. C, Eqs. 3-4, of the ePrint version).

[CCCFGS26, §7] commits to each of the `kL` component polynomials
separately and opens each prime with its own queries and challenges.
Sharing the ring commitment, the query positions and the challenges costs
no soundness: prime `i`'s argument needs its challenges to come after the
messages they answer, and its queries to be uniform and drawn after every
oracle they check is committed, which holds (the ring trees precede the
protocol, the queries follow every prime's folds); and a ring leaf holds
every component at its position, as a shared layer leaf every prime's
fiber, which includes what the paper's verifier reads there.

The soundness error is one prime's,
`2d/(gamma^3·|F|) + (2l + kM - 1)/|F| + (kC - 1)/|F| + (1 - delta + gamma·d)^rep`
(`BatchFoldEval.soundness_error`), with `|F|` the size of the smallest
`F_i` (also the size of the set the shared challenges come from), `delta`
the proximity parameter admissible for the smallest residue code distance
and `d` the code's depth -- not `L`
times it, as the paper's `L + 1` independent runs are stated. The ring
commitment and the statement fix, before any challenge, at which primes the
components fail to be codewords satisfying the component claims; a false
bundle fails at some prime, and the verifier accepts only if that prime's
checks pass, whose probability the expression bounds whatever the other
primes do. Round-by-round soundness, which Fiat-Shamir needs, composes the
same way ([BCFW25] proves it for parallel copies of an interactive oracle
reduction), and the ring sumcheck -- through the CRT, per-prime sumchecks on
one shared challenge -- has no factor for the number of primes either
[CCCFGS25, Thm. 2.6]. One term rests on an assumption: `2d/(gamma^3·|F|)`
is [ZCF24]'s for fold challenges uniform over the whole field, and here
they are uniform over a subset of size `|F|`, which keeps the bound if it
comes from counting the challenges that fold badly (the ring `BasefoldEval`
makes the same assumption).

**The PIOP world composes directly**: sumcheck-style reductions end in
`Relation_Eval` claims carrying oracles, and `BasefoldEval` *is* the
compiler step of [CHMMVW20] ("queries become opening claims") for them —
it resolves the commitment from `scheme.commitments` and proves against
it, no bridge relation or extra DAG level: a reduction from
`Relation_Eval` to a separate "open" relation would be a pure relabeling —
no messages, no soundness cost.
The full compiled chain is `Relation_Sum -> Sumcheck -> Relation_Eval ->
BasefoldEval`, with `scheme.commit(f)` run *before* the IOP, so under
Fiat-Shamir the commitment precedes every challenge that fixes the
evaluation point.

## 4. The pad commitment (`pad_commitment.py`)

A zero-knowledge run of `vfhe.piop` masks its exposed messages with a
committed uniform pad and proves the verifier's checks by an argument on
the pad (piop.md, "Zero-knowledge by masking the transcript"). The
argument needs a commitment to a few vectors, the pad `h` and one mask
`g` per repetition, and a test that a sent vector `z` is the combination
`g + c h` of two of them. `InterleavedReedSolomonCommitment` is that
commitment for vectors over fields, as in Ligero [AHIV17, §4.1] and its
uses for masked transcripts [FS24; DHRR26]. It is not a polynomial commitment: no
evaluation is ever opened, only the combination is tested.

**Encoding.** The entries of a vector over one field, `K` of them with
the `encoding_randomness` uniform entries the scheme asks the run for,
are the coefficients of a polynomial of degree below `K`, lowest first
with the encoding randomness last. The codeword is its values at the
points `1, ..., m`, for `m` the least power of two that is
`inverse_rate` times the longest domain's `K`. The points are distinct
when the field's characteristic exceeds `m`; a field where it does not is
refused, by the prover and by the verifier. Any `encoding_randomness`
symbols of a codeword are uniform whatever the other entries are, so with
`encoding_randomness = queries` the opened symbols show nothing: the code is zero-knowledge [ISVW13]. A run over several
fields has one codeword per field, all of length `m`.

**Commitment.** One Merkle tree over the `m` positions. The leaf of a
position is a fresh 32-byte salt followed by the digest of that
position's symbol in each field, so the authentication paths show nothing
about the leaves that stay closed. The commitment is the root.

**Test.** After the prover's answers the verifier draws `queries`
distinct positions (`query_positions`, from the challenge `zk/queries`).
The prover opens every commitment there, under `<label>/opening`: the
symbols, the salts and the paths. The verifier checks the paths, encodes
each answer at the opened positions only, and compares with the
combination of the opened symbols. The encoding is linear, so an honest
answer passes.

**Parameters.** `soundness_error(exposed_space)` reports

```text
((D + 2) / |F|)^repetitions + (1 - (D + 1) / m)^queries
```

with `F` the smallest field of the run, `d = m - K + 1` the minimum
distance for the longest domain and `D` the largest integer with
`3 D < d`. The second term is the chance that the opened positions miss
`D + 1` disagreements, as in the test of interleaved codes of
[AHIV17, Thm. 4.4 and its case `e < d/3`]; the first is the chance, per
repetition, that a challenge `c` hides a committed word that is `D`-far
from the code, or a false check. The default `queries` is the fewest
that bring the second term to `2^-security_bits`: 309 at inverse rate 4.
A field of fewer than about `2^security_bits` elements needs
`repetitions` above one.

**Cost.** The encoding is Horner's rule on the whole vector of points,
`K` vector operations of length `m` for the prover and of length
`queries` for the verifier: quadratic for the prover. That suits the
pads of the protocols compiled so far, of at most a few thousand entries;
a larger pad wants a transform (§5).

## 5. Hiding commitments (`Basefold(..., hiding=True)`)

With `hiding=True`, over a field, a commitment and one evaluation proof
show nothing about the committed polynomial beyond the proof's statement.
The scheme and `BasefoldEval` are the same classes; the option changes
what `commit` encodes and adds a mask to the batched opening. The
construction is the standard one for FRI-type schemes (Aurora
[BCRSVW19, §7.1]; [Dia25, Construction 4.1] for basefold in
characteristic two), in three parts.

**Encoding randomness.** A table `f` of `2^n` entries is committed as the
table `(f, U)` of `2^(n+1)` entries with `U` uniform, that is, the
polynomial `f + Y (U - f)` with one more variable `Y`, the last of the
order. The code therefore encodes twice the committed size. `Y` is the
top variable of every base message, so `U - f` fills the upper half of
the coefficients of every base message.

- In the Reed-Solomon instantiation the codeword is the sum of `f`'s and
  of `X^(2^n)` times the codeword of a uniform polynomial of degree below
  `2^n`, so any `2^n` of its symbols are uniform whatever `f` is.
- The general code is not MDS, and the statement is about *columns*: the
  `2^d` positions above one base point `x_j`. Unrolling the `d` folds,
  the symbols of column `j` are an invertible image of the values
  `m_a(x_j)` of the `2^d` base messages at `x_j`, since one level maps a
  pair `(u, v)` to `(u + t v, u - t v)` with `t != 0`. A base message is
  `g_a(X) + X^(k0/2) rho_a(X)` with `rho_a` uniform of degree below
  `k0/2`. On at most `k0/2` distinct points the values of `rho_a` are
  uniform (a Vandermonde matrix), and `x_j^(k0/2) != 0` when the points
  are nonzero, which the code ensures. So all the symbols of any `k0/2`
  columns are uniform whatever `f` is; `k0/2 + 1` whole columns hold more
  symbols than there is randomness. `U` is uniform in the whole field,
  also when the twists lie in its prime subfield (`twist_field="prime"`).

`Y` is the last variable because a fold of the first one would pair the
symbols `Enc(f) +- t Enc(U - f)`, whose sum shows `Enc(f)`.

**Salted leaves.** The commitment's tree is `Merkle.salted` of
`vfhe.crypto`: a leaf is hashed with a fresh 32-byte salt [BCS16, §3],
opened with it, so the digests on an authentication path show nothing
about the leaves that stay closed. The
trees of the folded codewords are not salted: they are those of the
masked combination below.

**A mask per proof.** The randomness alone does not hide an evaluation
proof, since each fold halves it. The prover commits to a uniform
polynomial `R` of the committed size, sends its value at the point, and
after the challenge `alpha` proves, with the unmodified evaluation
protocol, the value `v = R(z) + sum_c alpha^(c+1) y_c` of
`u = R + sum_c alpha^(c+1) f_c`. `u` is uniform, so the rounds, the
folded codewords and the base table are those of a uniform polynomial
with value `v`. A query opens the leaf of each committed codeword, the
mask's included, with its salt, and the verifier combines the leaves.
`R(z)` is sent before `alpha`, which is what binds each `y_c`.

In a zero-knowledge run of `vfhe.piop` the claimed values `y_c` come from
masked messages, `R(z)` is an exposed message, `v` and every other message
are shielded, and `v = R(z) + sum_c alpha^(c+1) y_c` is one of the run's
equality tests. In any other run the protocol is an evaluation protocol
like `BasefoldEval`, and shows the values.

**Limits.** A proof opens `rep` leaves of `2^schedule[0]` symbols, each
inside one column and no two in the same column. One commitment hides
its polynomial while the leaves opened over all its proofs fit what the
randomness covers: `2^n` symbols in the Reed-Solomon instantiation,
`k0/2` columns in the general code. `BasefoldEval` refuses a `rep`
above that for one proof (`rep > k0/2` on the general code), and
`basefold_parameters(..., hiding=True)` only chooses codes with
`k0 >= 2 rep`, up to `max_k0 = 1024` by default, with the mask counted
as one more polynomial in the bound and the size. A commitment opened in
several proofs is counted by the application. Claims at several points are reduced to one as without the
option, and the values at the common point are then exposed messages of a
zero-knowledge run.

**Oracles sent during a run.** `BasefoldMessages` over hiding schemes
(`from_code(..., hiding=True)`, `basefold_messages(..., hiding=True)`)
commits every table a protocol sends with fresh randomness and salts, and
the root is a shielded message of a zero-knowledge run. All claims on
commitments under one scheme that wait together are opened by one proof,
and a claim waits while another statement can still produce one on the
same commitment, so a run opens each commitment once and stays within its
randomness. The sizes sent as their entries are masked by the run instead;
outside a zero-knowledge run they show the table.

## 6. WHIR (`reed_solomon.py`, `whir.py`)

**WHIR** [ACFY24b] is a second scheme for multilinear polynomials, over a
field only, and only a field with roots of unity of order twice the number
of columns of the committed codeword. It has the shape of basefold in this
module: `Whir` is the scheme (`commit`, `open`), `WhirCommitment` and
`WhirOpening` the public and the prover's side of a commitment, and
`WhirEval` the evaluation protocol on `Relation_Eval`.

**The code.** `SmoothReedSolomon(field, num_vars, inverse_rate, folding)` is
the Reed-Solomon code of the polynomials of degree below `2^num_vars` on
the odd powers of a root of unity, which is the output of arith's
negacyclic transform. It is stored in *columns* of `2^folding` elements:
the coefficient vector is read as `2^folding` interleaved messages, each
encoded on `inverse_rate * 2^(num_vars - folding)` points, and column `j`
holds the `2^folding` codewords' symbols at point `j`. A Merkle leaf is a
column. The column of a point `z` holds the coefficients of the polynomial
of degree below `2^folding` that takes the codeword's values on the block
of `z` (the `2^folding` points whose `2^folding`-th power is `z`), so the
codeword folded `folding` times at challenges `a`, at `z`, is the
multilinear polynomial with the column's coefficients evaluated at `a`
(`fold_columns`): no twist table, no division, no state per level. This is
the alternative of [ACFY24b, sec. 2.1.4], and a relabelling of the paper's
oracle block by block.

**The protocol** is [ACFY24b, Construction 5.1], with its Construction 5.5
for the first constraint; the docstring of `whir.py` states it. Each
iteration runs `folding` rounds of the product sumcheck that basefold
runs, sends the encoding of the folded polynomial at half the length
(under a Merkle root), answers an out-of-domain sample, and opens columns
of the previous codeword at positions from `query_positions`. The last
iteration sends the remaining polynomial as its table.

Three choices are this library's and not the paper's:

- the columns in place of the blocks, above;
- distinct query positions, where the paper draws them independently;
- the out-of-domain sample of the committed codeword is a hash of the
  scheme's parameters and the root, computed when the commitment is made,
  and its answer is part of the commitment. In the paper's compiler
  [ACFY24b, Construction 7.4] the verifier sends that sample after the
  oracle, inside one run.

**Parameters.** `whir_parameters(field, num_vars, security_bits)` searches
the inverse rates, one folding parameter from 2 to 6 for every iteration
and the number of iterations, and returns the shape with the smallest
expected proof whose `whir_soundness_error` is at most the target. By
default it tries the rates 1/2 and 1/4 in unique decoding, where lower ones
shorten the proof by a few percent only, and down to 1/16 in the Johnson
regime. The error is the sum of the round-by-round errors of [ACFY24b,
Theorems 5.2 and 5.6]; the docstring of `whir_soundness_error` lists the
terms. Each codeword is analysed in one of two regimes (`whir_proximity`):

- *unique decoding*, the default: proximity parameter just below
  `(1 - rate) / 2`, list size 1. Every bound is in [ACFY24b].
- *up to the Johnson bound* (`regime="johnson"`): proximity parameter
  `1 - (1 + 1/(2 mu)) sqrt(rate)` for a multiplicity `mu`, on the mutual
  correlated agreement theorem of [BCGM25], which [ACFY24b] only
  conjectured. The search takes it for the codewords whose field
  terms leave room and unique decoding for the others.

The terms in the field's size ask for about `security_bits + 20` bits
before any parameters exist, so the fields below about 150 bits have none
at 128 bits, and the Johnson regime starts to pay from about 200 bits. The
capacity regime of the paper's experiments rests on a conjecture that is
false as stated and is not offered.

**Several polynomials.** `WhirEval` is a bundle protocol whose bundle is
every pending claim under its scheme, as `BasefoldEval`'s. Claims on one
polynomial are combined into the first constraint. Claims on several
polynomials follow [ACFY24b, Construction 7.4], after the reduction to a
common point that Basefold's batched opening uses (`_prove_common_point`,
`_verify_common_point` in `basefold.py`, shared by the two schemes): the
prover sends every polynomial's value at the out-of-domain points of every
commitment of the bundle (`s^2` elements for `s` commitments with one
sample each; at its own points a polynomial must repeat its commitment),
the verifier draws `alpha`, and the run is on
`sum_c alpha^c f_c` with one claim at the common point and one per
out-of-domain point. The combined codeword is never sent: each commitment
answers the queries on the first codeword with its own columns, and the
verifier combines them. `whir_soundness_error` counts such a run in unique
decoding only.

`WhirMessages` compiles oracle messages with WHIR, one scheme per table
size; its message is the commitment, a root and the out-of-domain values.
Each table it commits has its own out-of-domain point, where the paper's
compiler gives the tables of one round a common point.

**Tables over a prime field, challenges in an extension.** `Whir(base,
..., challenge_domain=extension)`, for a prime field `base` and an
extension of it, both `ExtensionField`s or both `PseudoMersenneField`s. The
committed codeword, its tree and the columns a proof opens on it are over
`F_p`; the claims' points and values, the out-of-domain values, the later
codewords and the final polynomial are over the extension. The prover
embeds the table once (`embed`) and runs on the embedded
table; the verifier rejects a column that is not a vector over `F_p`, and
embeds the opened columns to fold them at challenges of the extension. A
Reed-Solomon code over the extension on points of `F_p` is a Reed-Solomon
code, so every bound holds with the extension's size and the same queries;
and a codeword of it close to a word with values in `F_p` has its
coefficients in `F_p`, since a polynomial with a coefficient outside `F_p`
takes values in `F_p` on fewer points than its degree. [ACFY24b, sec. 6.2]
measures this setting; it states no theorem for it.

This is how a statement over a prime of 84 to 150 bits is proven at 128
bits: the prime alone is too small for the bounds, and its quadratic
extension is not. The prime needs the 2-adicity of the committed codeword,
which pseudo-Mersenne primes below 84 bits rarely have.

A committed oracle has the field of its table as `domain` and the extension
as `challenge_domain` (`vfhe.piop`), so `Sumcheck`, `Zerocheck` and the
other protocols that draw in an oracle's challenge domain run on it with
the soundness of the extension. The range, lookup and polynomial identity
protocols of `vfhe.piop` draw in their own field instead, here `F_p`.

**Not there yet**: hiding.

## 7. Roadmap

1. **C kernels for the ring code above the base** (`fold_at` is
   per-position Python over `Polynomial`, one `Polynomial * list` scaling
   per entry, and the general code's encoder is the same recursion in
   Python; the field code is whole-vector throughout, and only the base
   transform is native over the ring). Multithreading the per-prime,
   per-coefficient-slot columns of `rs_encode` is the other easy win —
   they are independent transforms.
2. **The pad commitment** (§4): a transform for its encoding in place of
   Horner's rule, and entries over `R_q`.
3. **Hiding commitments** (§5) over `R_q`.

## Bibliography

- **[BCGM25]** Sarah Bordage, Alessandro Chiesa, Ziyi Guan, Ignacio
  Manzur. *All Polynomial Generators Preserve Distance with Mutual
  Correlated Agreement*. CCC 2026. doi:10.4230/lipics.ccc.2026.24. ePrint
  2025/2051.
  <https://eprint.iacr.org/2025/2051>
- **[ACFY24b]** Gal Arnon, Alessandro Chiesa, Giacomo Fenzi, Eylon Yogev.
  *WHIR: Reed-Solomon Proximity Testing with Super-Fast Verification*.
  EUROCRYPT 2025. ePrint 2024/1586. <https://eprint.iacr.org/2024/1586>
- **[BCRSVW19]** Eli Ben-Sasson, Alessandro Chiesa, Michael Riabzev,
  Nicholas Spooner, Madars Virza, Nicholas P. Ward. *Aurora: Transparent
  Succinct Arguments for R1CS*. EUROCRYPT 2019.
  doi:10.1007/978-3-030-17653-2_4. ePrint 2018/828.
  <https://eprint.iacr.org/2018/828>
- **[Dia25]** Benjamin E. Diamond. *Zero-Knowledge Polynomial Commitment
  in Binary Fields*. ePrint 2025/1015.
  <https://eprint.iacr.org/2025/1015>
- **[AHIV17]** Scott Ames, Carmit Hazay, Yuval Ishai, Muthuramakrishnan
  Venkitasubramaniam. *Ligero: Lightweight Sublinear Arguments Without a
  Trusted Setup*. CCS 2017. doi:10.1145/3133956.3134104. ePrint 2022/1608.
  <https://eprint.iacr.org/2022/1608> (the test of interleaved
  Reed-Solomon codes).
- **[ISVW13]** Yuval Ishai, Amit Sahai, Michael Viderman, Mor Weiss.
  *Zero Knowledge LTCs and Their Applications*. APPROX-RANDOM 2013.
  doi:10.1007/978-3-642-40328-6_42. (Zero-knowledge codes.)
- **[FS24]** Matteo Frigo, abhi shelat. *Anonymous Credentials from ECDSA*.
  ePrint 2024/2010. <https://eprint.iacr.org/2024/2010>
- **[DHRR26]** Rahul Dalal, Tamir Hemo, Eugene Rabinovich, Ron Rothblum.
  *VEIL: Lightweight Zero-Knowledge for Hash-Based Multilinear Proof
  Systems*. ePrint 2026/683. <https://eprint.iacr.org/2026/683>
- **[ZCF24]** Hadas Zeilberger, Binyi Chen, Ben Fisch. *BaseFold:
  Efficient Field-Agnostic Polynomial Commitment Schemes from Foldable
  Codes*. CRYPTO 2024. ePrint 2023/1705.
  <https://eprint.iacr.org/2023/1705>
- **[ACGS24]** Diego F. Aranha, Anamaria Costache, Antonio Guimarães,
  Eduardo Soria-Vazquez. *HELIOPOLIS: Verifiable Computation over
  Homomorphically Encrypted Data from Interactive Oracle Proofs is
  Practical*. ASIACRYPT 2024, pp. 302–334, Springer, 2024.
  doi:10.1007/978-981-96-0935-2_10. ePrint 2023/1949.
  <https://eprint.iacr.org/2023/1949>
- **[BCFW25]** Benedikt Bünz, Alessandro Chiesa, Giacomo Fenzi, William
  Wang. *Linear-Time Accumulation Schemes*. TCC 2025, Springer, 2025.
  doi:10.1007/978-3-032-12287-2_13. ePrint 2025/753.
  <https://eprint.iacr.org/2025/753>
- **[BBHR18]** Eli Ben-Sasson, Iddo Bentov, Yinon Horesh, Michael Riabzev.
  *Fast Reed-Solomon Interactive Oracle Proofs of Proximity*. ICALP 2018.
  <https://drops.dagstuhl.de/opus/volltexte/2018/9018/>
- **[BCS16]** Eli Ben-Sasson, Alessandro Chiesa, Nicholas Spooner.
  *Interactive Oracle Proofs*. TCC 2016-B. ePrint 2016/116.
  <https://eprint.iacr.org/2016/116> (the compiler that turns oracles into
  Merkle roots).
- **[BFS20]** Benedikt Bünz, Ben Fisch, Alan Szepieniec. *Transparent
  SNARKs from DARK Compilers*. EUROCRYPT 2020. ePrint 2019/1229.
  <https://eprint.iacr.org/2019/1229>
- **[CBBZ23]** Binyi Chen, Benedikt Bünz, Dan Boneh, Zhenfei Zhang.
  *HyperPlonk: Plonk with Linear-Time Prover and High-Degree Custom Gates*.
  EUROCRYPT 2023, LNCS 14005, pp. 499–530, Springer, 2023. ePrint 2022/1355.
  <https://eprint.iacr.org/2022/1355>
- **[CHMMVW20]** Alessandro Chiesa, Yuncong Hu, Mary Maller, Pratyush
  Mishra, Psi Vesely, Nicholas Ward. *Marlin: Preprocessing zkSNARKs with
  Universal and Updatable SRS*. EUROCRYPT 2020. ePrint 2019/1047.
  <https://eprint.iacr.org/2019/1047>
- **[GNS23]** Chaya Ganesh, Anca Nitulescu, Eduardo Soria-Vazquez.
  *Rinocchio: SNARKs for Ring Arithmetic*. Journal of Cryptology 36, 2023.
  ePrint 2021/322. <https://eprint.iacr.org/2021/322>
- **[CCCFGS25]** Ignacio Cascudo, Anamaria Costache, Daniele Cozzo, Dario
  Fiore, Antonio Guimarães, Eduardo Soria-Vazquez. *Verifiable Computation
  for Approximate Homomorphic Encryption Schemes*. CRYPTO 2025. ePrint
  2025/286. <https://eprint.iacr.org/2025/286>
- **[CCCFGS26]** Ignacio Cascudo, Anamaria Costache, Daniele Cozzo, Dario
  Fiore, Antonio Guimarães, Eduardo Soria-Vazquez. *Batch, Pack, and Prove:
  More Efficient Verifiable Computation for CKKS*. ASIACRYPT 2026, to
  appear. (The appendix on BaseFold has the minimum-distance bound
  `foldable_relative_distance` reports by default.)
