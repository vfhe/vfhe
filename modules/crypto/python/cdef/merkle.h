// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
// Python-facing ABI of the Merkle tree (crypto/c/src/merkle.c, prototyped in
// crypto/c/include/merkle.h). The tree handle is passed as `void *`; digests are
// plain byte buffers (cffi accepts a `bytes` object for a `const uint8_t *`).

void merkle_hash(uint8_t *out, const uint8_t *in, uint64_t len);
void merkle_join_digests(uint8_t *out, const uint8_t *const *parts, uint64_t part_count,
                         uint64_t count);
void *merkle_new(uint64_t size);
void merkle_free(void *mk);
void merkle_commit(void *mk, const uint8_t *leaf_digests);
void merkle_get_root(uint8_t *out, void *mk);
void merkle_open(uint8_t *out, void *mk, uint64_t index);
void merkle_open_many(uint8_t *out, void *mk, const uint64_t *indices, uint64_t count);
bool merkle_verify(const uint8_t *root, uint64_t index, const uint8_t *path, uint64_t path_len,
                   const uint8_t *leaf_digest);
int64_t merkle_verify_many(const uint8_t *root, const uint64_t *indices, const uint8_t *paths,
                           uint64_t path_len, const uint8_t *leaf_digests, uint64_t count);
uint64_t merkle_multiproof_length(uint64_t log_size, const uint64_t *indices, uint64_t count);
uint64_t merkle_open_multiproof(uint8_t *out, void *mk, const uint64_t *indices, uint64_t count);
bool merkle_verify_multiproof(const uint8_t *root, uint64_t log_size, const uint64_t *indices,
                              uint64_t count, const uint8_t *leaf_digests, const uint8_t *proof,
                              uint64_t proof_len);
