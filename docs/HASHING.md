# What a proof hashes

For developers building non-interactive proofs on `vfhe.piop` and
`vfhe.polycom`. This page lists the bytes behind every Fiat-Shamir challenge,
in order, and says how the library's uses of its hash function are kept apart.
It describes what is computed; it makes no claim about the security of a
protocol.

> **Warning:** vfhe is pre-release and not audited. The encodings below can
> change between versions, and proofs made before a change then stop verifying.

## Notation

The library has one hash function, BLAKE3. Proofs use three of its modes:

- `H(m)` is the 32-byte BLAKE3 digest of `m`: `vfhe.crypto.hash_bytes`.
- `K(name, m)` is the 32-byte digest of `m` in BLAKE3's *keyed* mode, under
  the key that is `name` in ASCII, zero-padded to 32 bytes.
- `D(context, m)` is the output stream of BLAKE3's *derive-key* mode, with
  `context` as the context string and `m` as the key material.

BLAKE3 separates its modes by a flag in every compression, so that a digest
in one mode does not stand for an input in another.

`a | b` is concatenation. A quoted word stands for its ASCII bytes. `LE64(n)`
is `n` as 8 little-endian bytes.

`chain(p_1, ..., p_k)` is `vfhe.crypto.chain_digest([p_1, ..., p_k])`:

```text
c_0 = H("vfhe.chain")
c_i = H(c_{i-1} | p_i)        chain(p_1, ..., p_k) = c_k
```

## The Fiat-Shamir chain

An `IOP` built with `fiat_shamir=True` keeps one running hash over its
transcript. A protocol written without an `IOP` gets the same chain, entry
by entry, from `vfhe.piop.FiatShamirChain`. In this section `digest(v)` is
`vfhe.piop.element_digest(v)`.

### The seed

Before the first message, the chain is seeded with the claim and with the
verifier's configuration:

```text
seed     = chain(digest(statement), registry)
registry = chain("registry", digest(domain), [pad commitment], e_1, ..., e_k)
e        = chain(digest(relation class), digest(oracle kind), digest(protocol))
```

- There is one `e` per registered protocol. They are sorted, so the order of
  registration does not matter.
- The pad commitment's digest is there in a zero-knowledge run only.
- `digest(protocol)` covers the protocol's class and what its `parameters()`
  returns.
- `digest(statement)` covers the relation's name, its index and every declared
  field, each field under its name.

### The entries

Entry `i` of the transcript has a label and a value:

```text
h_0 = H("seed" | seed)
h_i = H(h_{i-1} | H(label_i) | digest(value_i))
```

Entries are the prover's messages **and** the verifier's challenges, in the
order they are written. `Transcript.order` lists their labels after a run, and
`Transcript.state(i)` returns `h_i`.

### The challenges

A challenge `label`, drawn when `i` entries are written, is one of

| Call | Value |
|---|---|
| `challenge(label, domain)` | `domain.random_exceptional(seed=H(h_i \| "challenge" \| label))` |
| `challenge_bits(label, bits)` | the first `ceil(bits / 8)` bytes of `H(s \| LE64(0)) \| H(s \| LE64(1)) \| ...`, with `s = H(h_i \| "bits" \| label)` |

The challenge then becomes entry `i + 1`. So a challenge depends on the
statement, the registry, every earlier message and its label, every earlier
challenge, and its own label.

Two cases differ in what is written, not in the formulas:

- **AND-composition** (`IOP.and_composition`). Round `j` draws one 256-bit
  entry `<label>/round<j>`, the round's seed `r`. Every sub-protocol gets its
  challenge from `r` alone: `domain.random_exceptional(seed=r)`, the
  composition's `challenge_sampler(r, domain)` when it has one, or for
  `challenge_bits` the expansion above with `s = "bits" | r`. The labels the
  sub-protocols give their challenges are not hashed.
- **Zero-knowledge runs.** The first entry is the pad's commitment, `zk/pad`.
  Then come the protocols' entries: messages of ring or field elements as they
  are sent, that is masked, and shielded messages unmasked. The entries of the
  argument on the pad follow, all under `zk/`. `Transcript.write` ignores
  whether a message is shielded when it hashes it.

### What the chain does not cover

- A message written after the last challenge changes no challenge. Only the
  verifier's checks constrain it.
- The challenge's domain is not hashed with its label. The registry covers the
  `IOP`'s domain, and a protocol's own domain when `parameters()` returns it.
- `prover` and `verifier` classes, a `challenge_sampler`, and the layering
  function given to `Composed` are not hashed. A protocol that takes such a
  choice as an argument must return something that identifies it from
  `parameters()`.
- No version of the library is hashed.

An entry is hashed when the next challenge is drawn, not when it is written.
Do not change a message in place after writing it.

### Adding a context of your own

To tie a proof to an application, a session or a user, seed the chain
yourself, before `prove` and before `verify`:

```python
from vfhe.crypto import chain_digest
from vfhe.piop import element_digest


def bind_context(iop, statement, context: bytes) -> None:
    parts = [element_digest(context), element_digest(statement)]
    iop.transcript.bind(chain_digest([*parts, iop.registry_digest()]))
```

Register every protocol first. **An `IOP` leaves a seed that is already set as
it is**, so a seed that omits the statement or the registry gives a proof whose
challenges do not depend on them.

The seed acts through the challenges only. A proof in which no message depends
on a challenge, such as a sumcheck over one variable, verifies under every
context.

## Digests of values

These are the `digest(v)` of the chain, and what a statement's fields and a
protocol's parameters are hashed by.

| Value | Digest |
|---|---|
| `bytes`, `bytearray`, `memoryview` | `H("bytes" \| v)` |
| `int`, `bool` | `H("int" \| v)`, in the fewest two's-complement little-endian bytes |
| `str` | `H("str" \| v)` |
| `None` | `H("none")` |
| a class | `H("class" \| module.qualname)` |
| a protobuf message | `H("proto" \| its serialization)` |
| `list`, `tuple` | `chain("seq", digest of each item)` |
| `dict` | `chain("dict", digest of each key and value)`, in insertion order |
| `Statement`, `Protocol`, `Proof` | `chain("statement", ...)`, `chain("protocol", ...)`, `chain("proof", ...)` |
| a relation's declared index, the shape of a sparse family | `chain("index", ...)`, `chain("family-shape", ...)` |
| `EqOracle`, `ClosedFormOracle`, `VirtualOracle`, `ImplicitOracle` | `chain("eq", ...)`, `chain("closed_form", ...)`, `chain("virtual", ...)`, `chain("implicit-handle", ...)` |
| `CommittedOracle` | `H("committed" \| digest of the commitment)` |
| `TableOracle` | the digest of its table |
| `MLE`, `SparseMLE` | `chain("mle", basis, variables, H(entries))`, `chain("sparse", variables, entries)` |
| `MLE_Variable` | `H("name" \| name)` |
| `Ring`, `Field` | `chain("ring", N, split degree, primes)`, `chain("field", prime, degree, w)` |
| `FieldVector` | `H("field-vector" \| H(coefficients))` |
| `FieldElement`, `Polynomial` | `H(coefficients)`, **no tag** |
| `MerklePath` | `H("merkle-path" \| siblings)` |
| `FoldableRS`, `FieldFoldableRS` | `chain("foldable-rs", ...)`, `chain("field-foldable-rs", ...)` |
| `Basefold`, hiding `Basefold` | `chain("basefold", ...)`, `chain("basefold-hiding", ...)` |
| a `Basefold` commitment | `H("basefold-commitment" \| root \| digest(variables))` |
| `SmoothReedSolomon` | `chain("smooth-reed-solomon", digest(field), ...)` |
| `Whir` | `chain("whir", digest of each codeword's code, ...)` |
| a `Whir` commitment | `chain("whir-commitment", root, digest(variables), digest(out-of-domain values))` |
| `WhirMessages` | `chain("whir-messages", ...)` |
| the opened leaves of a layer | `chain("layer-answers", ...)`; ring elements in it as `H("ring-word" \| H(coefficients))` |
| `OracleMessages`, `BasefoldMessages` | `H("oracle-messages")`, `chain("basefold-messages", ...)` |
| `IdealPadCommitment`, `InterleavedReedSolomonCommitment` | `chain(H("ideal-pad-commitment"), ...)`, `chain(H("interleaved-reed-solomon-commitment"), ...)` |

The coefficients of a field element, a vector or a polynomial are the words the
library stores (a pseudo-Mersenne element's are its canonical big-endian
encoding; over the quadratic extension, the encodings of the two coefficients
in order), and a polynomial's are those of its mul-domain form.

What follows for a caller:

- `True` and `1` have one digest. So do a list and a tuple of the same items,
  and the three bytes-like types.
- The digest of an element, a vector or a table **does not say over which ring
  or field it is**: `5` modulo one prime and `5` modulo another have one
  digest. The registry covers the `IOP`'s domain. When a statement's tables
  are over another domain, put that domain in the relation's index or in a
  protocol's `parameters()`.
- Variables are hashed by name. Two different variables of one statement need
  two different names; otherwise `f(x, y)` and `f(y, x)` have one digest.
- A relation is hashed by its `name` in a statement, and a `ClosedFormOracle`
  by its `identity`. Both must determine what they name, parameters included.

## Merkle trees

| Use | Digest |
|---|---|
| inner node | `K("vfhe Merkle node", left \| right)` |
| leaf over field elements | `H` of the coefficients of the leaf's elements, in order |
| leaf over ring elements | `H` of the digests of the leaf's elements, in order |
| leaf that joins several arrays (`join_digests`) | `H` of one digest from each array |
| salted leaf (`Merkle.salted`) | `H(leaf digest \| salt)` |

Inner nodes are hashed under a key and leaves are not, so a leaf is never
mistaken for a node, whatever bytes it holds. A node costs one compression,
as a plain hash of its 64 bytes would.

A tree is padded to a power of two with leaf digests of 32 zero bytes, and
its root says neither its depth nor its number of leaves. The verifier gives
the depth itself: `Merkle.verify`, `Merkle.verify_many` and
`Merkle.verify_multiproof` all take it as `log_size`, and refuse an opening
of another length. The commitment schemes of `vfhe.polycom` pass the depth
their parameters give.

## Seeds and samplers

Everything expanded from a caller's seed uses the derive-key mode. BLAKE3 gives
that mode other flags than the plain hash, so these inputs are apart from every
`H` above, and from one another by context:

| Use | Context | Key material |
|---|---|---|
| `Field.random_element(seed)` and field challenges | `field_sample_element` | `seed \| LE64(attempt)` |
| the same over a pseudo-Mersenne field | `pmf_sample_element` | `seed` |
| `FieldVector.sample_random`, `Field.element_from_seed` | `field_vec_sample` | `seed \| LE64(attempt)` |
| the same over a pseudo-Mersenne field | `pmf_vec_sample` | `seed` |
| element `i` over the quadratic extension of one, `i = 0` for `random_element` and challenges | elements `2 i` and `2 i + 1` of the row above | `seed` |
| ring challenges, `Field.random_exceptional` with a `bound` | `exceptional` | `seed \| LE64(attempt)` |
| tables of `FoldableRS` that are drawn per prime | `vfhe.polycom.foldable-code` | `table seed \| LE64(attempt)` |
| uniform rows of a ring element | `vfhe 2026-10-04 RNS polynomial mul-domain row from a seed` | `seed \| LE64(stream) \| LE64(prime)` |
| `DiscreteGaussian` with `sigma` up to 52 | `vfhe 2026-12-26 discrete Gaussian by a table from a seed` | `seed` |
| `DiscreteGaussian` with a larger `sigma` | `vfhe 2026-12-27 discrete Gaussian by rejection from a seed` | `seed` |
| `CenteredBinomial` | `vfhe 2026-12-26 centered binomial from a seed` | `seed` |
| `UniformTernary` | `vfhe 2026-12-26 uniform ternary from a public seed` | `seed \| LE64(attempt)` |
| rounded Gaussian noise | `vfhe 2026-11-25 rounded Gaussian from a secret seed` | `seed` |
| `seeded.below`, `below_many`, `bytes` | the caller's | `seed \| LE64(attempt)` |

`attempt` counts the redraws of rejection sampling. The rows of a ring element
take a 16-byte AES-128 key from `D` and expand that.

A context names the sampler and not its parameters. One seed given to one
sampler for two fields, two bounds or two widths gives *related* values: derive
a seed for each.

Three expansions use the plain hash instead:

| Use | Input of `H` |
|---|---|
| `challenge_bits`, as above | `s \| LE64(counter)` |
| the positions a commitment scheme opens (`polycom.query_positions`) | `challenge bytes \| LE64(counter)` |
| the seed of one table of a foldable code | `"vfhe.polycom.foldable-code" \| attempt \| tag length \| tag \| code seed`, the two numbers in 2 bytes each |

The first two have one form and are told apart by the seed alone. Draw a new
`challenge_bits` for each use of your own.

The out-of-domain points of a `Whir` commitment are not expanded from a
caller's seed: they are the challenges `out_of_domain/0`, `out_of_domain/1`,
... of a `FiatShamirChain` whose seed is
`chain("whir-out-of-domain", digest(scheme), root)`, drawn by the rule of
"The challenges" above. They depend on the scheme's parameters and on the
commitment's Merkle root, and on nothing else.

`vfhe.crypto.entropy` keeps one generator per thread, keyed from the hardware
or the operating system. A generator expands its key with AES-128 in counter
mode, or, on an engine without AES, with BLAKE3's *keyed* mode under that key;
neither is a plain hash of anything.

In deterministic mode (`entropy.seed`) the keys come from the seed instead,
in the derive-key mode:

| Use | Context | Key material |
|---|---|---|
| the key of the seeded stream | `vfhe 2026-12-27 key of a seeded entropy stream` | `seed` |
| the key of generator `i` | `vfhe 2026-12-27 key of one generator of it` | `stream key \| LE64(i)` |

and every generator then expands its key with BLAKE3's keyed mode, on every
engine.

## Hashing in your own application

The library calls `H` on inputs that have no tag and can hold any bytes:
leaves, field elements. **So no prefix you choose separates your use of
`hash_bytes` from the library's.** Use the derive-key mode, under a context
that is yours:

```python
from vfhe.crypto import seeded

receipt = seeded.bytes(32, b"example.org 2026-01-01 receipt", b"the data to hash")
```

- Write the context as a literal in the source, one per use. Start it with a
  name you own, and use none of the contexts above.
- `seeded.bytes` reads the data as one string. If you hash several fields, make
  the encoding say where each one ends.
- In C, `prng_seeded_bytes` and `blake3_hasher_init_derive_key` take a context
  as well. Do not share one context between `prng_seeded_bytes` and `seeded`:
  their key material differs only by the trailing counter.

For a value that belongs to a proof, do not hash it yourself. Write it as a
transcript message, or make it a field of the statement.
