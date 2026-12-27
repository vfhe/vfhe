<!-- SPDX-FileCopyrightText: 2026 The vfhe authors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# vfhe.crypto

The basic cryptographic primitives every other module builds on: randomness,
hashing and a vector commitment.

## Randomness

Two independent generators, in `c/src/prng.c` and `c/src/expand.c`, exposed
to Python as two singletons in `python/src/vfhe/crypto/prng.py`:

- `entropy` (`EntropyPRNG`) — the source of secret random values. Each thread has a
  generator that starts from 32 bytes of RDRAND or the kernel, expands them
  (AES-128 in counter mode where the CPU offers AES and the build is not
  portable, BLAKE3 otherwise), replaces its key after each read, and takes
  hardware bytes again every 2^30 bytes. `bytes(n)`, `below(bound)`,
  `below_many(count, bound)`, `normal(sigma)`, and the raw entry points
  behind them. `seed(seed)` makes the whole stream a function of a seed.
- `seeded` (`SeededPRNG`) — `below(bound, context, seed)` /
  `below_many(count, ...)` / `bytes(n, ...)`: values uniform in `[0, bound)`
  that are a pure function of `(context, seed)`, so both parties of a protocol
  can recompute them. `context` is a domain-separation tag — a fixed string
  literal per call site.

`entropy` may be drawn from on any number of threads at once: each thread
keeps a generator and a pool of its own, and a forked child starts new ones
rather than repeat its parent.

This is the library's only randomness: nothing else in the tree draws from
`secrets`, `random`, or the OS directly. Use `entropy` where a value must be
unguessable and `seeded` where it must be reproducible from a transcript.

- `c/src/expand.c`: AES-128 in counter mode (AES-NI/VAES, or table-based on
  the portable engine), and the seed expander built on it:
  `prng_expand_below` draws values below a bound from a public seed,
  identically on every engine. `prng.c` also uses its AES-NI path to expand
  the entropy stream where the CPU offers AES and the build is not portable.
- `c/src/normal.c`: the Box-Muller draw, beside the bytes it consumes.

`entropy.seed(seed)` makes everything the library draws from the entropy
stream a function of `seed`, until `entropy.clear_seed()`: keys, noise and
masks are then the same on every run, engine and platform, for a program
that draws on one thread (each thread has its own generator, handed out in
the order the threads first draw). `entropy.deterministic(seed)` does the
same for a block. A seeded stream is expanded with BLAKE3 on every engine.
It does not affect `seeded`, whose draws take their own seed.

## Hashing

- `c/src/hash.c` and `python/src/vfhe/crypto/hash.py`: `Blake3Stream`,
  incremental BLAKE3 with the `hashlib` interface (`update`, `digest`).

## Vector commitment

- `c/src/merkle.c` and `python/src/vfhe/crypto/merkle.py`: `Merkle`, a binary
  Merkle tree over BLAKE3 — a commitment to a list of arbitrary Python objects
  (`root`, `open(index)`, static `verify(root, index, path, leaf)`;
  `MerklePath` is the sibling list of one opening, without the index, which
  the verifier supplies itself). The only requirement on a leaf type is a
  `.hash()` method returning its digest (`vfhe.arith.FieldElement` has one); a
  `hash=` callable supplies it for types that do not
  (`hash=Polynomial.get_hash`). Leaf hashing is the Python layer's only
  per-leaf work — the tree itself is built in C.

  It is a primitive, not a protocol: `verify` is a local deterministic check
  with no challenges and no rounds. `vfhe.polycom`'s basefold PCS is its main
  consumer.
