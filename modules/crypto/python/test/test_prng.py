# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for vfhe.crypto.prng: the library's two generators.

`seeded` is the one whose contract callers depend on in detail -- `count`
values uniform in [0, bound), a pure function of (context, seed) -- so most
of what is asserted here is about it: that draws are independent of each
other, that the same arguments always give the same values, and that
different domain-separation tags give unrelated streams.

`entropy` is unpredictable by construction, so what can be checked is its
shape, its unbiased rejection loop, and that the test-only deterministic
override does what it says.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from vfhe.crypto import SEED_WORDS, entropy, seeded

SEED = b"prng-test-seed"


def sample(
    count: int, bound: int, context: bytes = b"test", seed: bytes = SEED
) -> list[int]:
    return seeded.below_many(count, bound, context, seed)


# --- the seeded sampler ----------------------------------------------------


def test_draws_are_independent_of_each_other():
    """Successive draws must differ: one value repeated `count` times is the
    failure mode of finalizing a hash state without advancing it."""
    bound = (1 << 61) - 1
    values = sample(64, bound)
    assert len(set(values)) == len(values)
    assert all(0 <= v < bound for v in values)


def test_is_a_pure_function_of_seed_and_context():
    assert sample(8, 1 << 40) == sample(8, 1 << 40)
    assert sample(8, 1 << 40, seed=b"other") != sample(8, 1 << 40)
    # domain separation: same seed, different tag -> independent stream
    assert sample(8, 1 << 40, context=b"other") != sample(8, 1 << 40)


def test_prefix_is_stable_as_count_grows():
    """Draw i must not depend on how many were asked for."""
    long = sample(32, 1 << 50)
    assert sample(8, 1 << 50) == long[:8]
    assert seeded.below(1 << 50, b"test", SEED) == long[0]


def test_a_window_is_the_slice_it_claims_to_be():
    """`start` must locate values by index, not draw and discard: the window
    and the prefix it sits inside have to be the same sequence."""
    whole = sample(64, (1 << 50) + 1)
    for start, count in ((0, 64), (1, 8), (17, 3), (63, 1)):
        assert (
            seeded.below_many(count, (1 << 50) + 1, b"test", SEED, start)
            == whole[start : start + count]
        )


def test_a_window_holds_where_rejection_is_heaviest():
    """A bound just above a power of two rejects about half the draws, which
    is where an index-local layout differs most from a running stream."""
    whole = sample(256, 257)
    for start in (0, 1, 128, 255):
        assert seeded.below_many(1, 257, b"test", SEED, start) == [whole[start]]
    assert all(0 <= v < 257 for v in whole)


def test_a_far_window_costs_nothing_to_reach():
    """The point of the indexed form: position 2^40 without the 2^40 before
    it. A sequential sampler could not return from this at all."""
    far = seeded.below_many(4, (1 << 61) - 1, b"test", SEED, 1 << 40)
    assert len(set(far)) == 4
    assert seeded.below_many(2, (1 << 61) - 1, b"test", SEED, (1 << 40) + 1) == far[1:3]


def test_respects_tight_and_degenerate_bounds():
    assert sample(16, 1) == [0] * 16  # only 0 is below 1
    assert all(v < 3 for v in sample(64, 3))  # rejection-heavy: mask covers 0..3
    # a bound one above a power of two exercises the mask's widening
    assert all(v < (1 << 32) + 1 for v in sample(64, (1 << 32) + 1))


def test_covers_its_range():
    """A sanity check on spread, not a statistical test: 512 draws below 2^61
    should not collapse into a narrow band."""
    bound = 1 << 61
    values = sample(512, bound)
    assert len(set(values)) == 512
    assert min(values) < bound // 4
    assert max(values) > bound - bound // 4


def test_seeded_bytes_are_reproducible():
    assert seeded.bytes(0, b"test", SEED) == b""
    out = seeded.bytes(64, b"test", SEED)
    assert len(out) == 64
    assert out == seeded.bytes(64, b"test", SEED)
    assert out != seeded.bytes(64, b"other", SEED)


def test_seeded_rejects_bad_arguments():
    with pytest.raises(ValueError, match=r"bound must be in \[1, 2\*\*64\)"):
        seeded.below_many(4, 0, b"test", SEED)
    with pytest.raises(ValueError, match=r"bound must be in \[1, 2\*\*64\)"):
        seeded.below_many(1, 1 << 64, b"test", SEED)
    assert seeded.below_many(1, (1 << 64) - 1, b"test", SEED)[0] < (1 << 64) - 1
    with pytest.raises(ValueError, match="count must be non-negative"):
        seeded.below_many(-1, 8, b"test", SEED)
    assert seeded.below_many(0, 8, b"test", SEED) == []


# --- the entropy-backed stream ---------------------------------------------


def test_entropy_bytes_have_the_right_shape_and_differ():
    assert entropy.bytes(0) == b""
    first, second = entropy.bytes(64), entropy.bytes(64)
    assert len(first) == len(second) == 64
    assert first != second
    # larger than the 1 KiB pool: served from a fresh seed
    assert len(entropy.bytes(4096)) == 4096
    with pytest.raises(ValueError, match="non-negative"):
        entropy.bytes(-1)


def test_a_seeded_context_holding_a_nul_byte_is_refused():
    # C reads the context as a string, so b"a\0b" would be the context b"a".
    with pytest.raises(ValueError, match="NUL"):
        seeded.below_many(4, 97, b"a\0b", b"seed")


def test_entropy_below_stays_in_range_and_spreads():
    assert entropy.below(1) == 0
    assert all(0 <= entropy.below(3) < 3 for _ in range(64))
    values = [entropy.below((1 << 61) - 1) for _ in range(64)]
    assert len(set(values)) == len(values)
    with pytest.raises(ValueError, match="bound must be at least 1"):
        entropy.below(0)


def test_entropy_below_many_covers_its_range_evenly():
    assert entropy.below_many(0, 3) == []
    assert entropy.below_many(5, 1) == [0] * 5
    values = entropy.below_many(30000, 3)
    assert set(values) == {0, 1, 2}
    # Each count is 10000 +- 82 (one standard deviation).
    assert all(abs(values.count(v) - 10000) < 500 for v in range(3))
    with pytest.raises(ValueError, match="bound"):
        entropy.below_many(4, 0)
    with pytest.raises(ValueError, match=r"bound must be in \[1, 2\*\*64\)"):
        entropy.below_many(4, 1 << 64)
    assert all(v < (1 << 64) - 1 for v in entropy.below_many(4, (1 << 64) - 1))
    with pytest.raises(ValueError, match="count"):
        entropy.below_many(-1, 3)


def test_entropy_normal_is_centred_and_scaled():
    """Not a distribution test: 4096 draws at sigma=100 should have a mean
    near zero and a spread of the right order."""
    draws = [entropy.normal(100.0) for _ in range(4096)]
    mean = sum(draws) / len(draws)
    assert abs(mean) < 20.0
    assert 50.0 < max(abs(d) for d in draws) < 1000.0


def test_the_raw_entry_points_are_reachable():
    """The seed source and the two expanders, exposed for completeness."""
    words = entropy.seed_words()
    assert len(words) == SEED_WORDS
    assert all(0 <= w < (1 << 64) for w in words)
    assert len(entropy.bytes_from_fresh_seed(32)) == 32
    assert len(entropy.bytes_from_pool(32)) == 32
    assert entropy.bytes_from_fresh_seed(32) != entropy.bytes_from_fresh_seed(32)


def test_deterministic_override_pins_and_releases_the_stream():
    with entropy.deterministic(12345):
        pinned = entropy.bytes(32)
    with entropy.deterministic(12345):
        assert entropy.bytes(32) == pinned
    with entropy.deterministic(54321):
        assert entropy.bytes(32) != pinned
    assert entropy.bytes(32) != pinned  # hardware entropy is back


def test_a_seed_defines_the_stream_on_every_engine():
    """A seeded stream is a definition: these are its first bytes, from the
    pool and from a long read, on every engine and platform."""
    entropy.seed(b"abc")
    try:
        assert (
            entropy.bytes(24).hex()
            == "b1f72959e8f0ddc226f3457b11a95ddbcb0f15f9adfc522c"
        )
        assert entropy.bytes(600)[:8].hex() == "82ef393c9fabfc1a"
        later = entropy.bytes(32)
        entropy.seed(b"abc")
        assert (
            entropy.bytes(24).hex()
            == "b1f72959e8f0ddc226f3457b11a95ddbcb0f15f9adfc522c"
        )
        entropy.bytes(600)
        assert entropy.bytes(32) == later
        # An integer is its eight little-endian bytes.
        entropy.seed(7)
        from_integer = entropy.bytes(64)
        entropy.seed((7).to_bytes(8, "little"))
        assert entropy.bytes(64) == from_integer
        entropy.seed(b"abd")
        assert entropy.bytes(64) != from_integer
    finally:
        entropy.clear_seed()
    assert entropy.bytes(24).hex() != "b1f72959e8f0ddc226f3457b11a95ddbcb0f15f9adfc522c"


def test_a_seed_reaches_every_draw_of_the_stream():
    def draws():
        return (
            entropy.below_many(64, 1000),
            entropy.normal(3.2),
            entropy.seed_words(),
            entropy.bytes_from_fresh_seed(40),
            entropy.bytes_from_pool(40),
        )

    with entropy.deterministic(b"one seed"):
        first = draws()
    with entropy.deterministic(b"one seed"):
        assert draws() == first
    assert draws() != first


def test_each_thread_reads_a_stream_of_its_own_under_a_seed():
    """Threads that draw one after the other get the generators in that
    order, so their bytes repeat from run to run and differ from each
    other."""

    def run():
        entropy.seed(b"threads")
        with ThreadPoolExecutor(max_workers=1) as first:
            a = first.submit(entropy.bytes, 48).result()
        with ThreadPoolExecutor(max_workers=1) as second:
            b = second.submit(entropy.bytes, 48).result()
        return a, b, entropy.bytes(48)

    try:
        one = run()
        assert run() == one
        assert len(set(one)) == 3
    finally:
        entropy.clear_seed()


def test_deterministic_override_does_not_reach_the_seeded_sampler():
    """A seed of the entropy stream does not reach the `seeded` sampler,
    whose draws are a function of their own arguments."""
    baseline = sample(8, 1 << 40)
    with entropy.deterministic(12345):
        assert sample(8, 1 << 40) == baseline


def test_entropy_from_several_threads_never_repeats():
    """Draws made on several threads at once -- cffi releases the GIL around
    each -- never meet, through the pool or past it."""

    def draw(_):
        return [entropy.bytes(16) for _ in range(256)] + [entropy.bytes(4096)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        draws = [chunk for chunks in pool.map(draw, range(8)) for chunk in chunks]
    words = [chunk[i : i + 8] for chunk in draws for i in range(0, len(chunk), 8)]
    assert len(set(words)) == len(words)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
# Earlier tests may leave the library's idle worker threads in the process,
# which Python warns about at a fork; the library handles them across a fork.
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_forked_child_does_not_repeat_its_parent():
    """The child inherits the parent's pool and must not serve it again."""
    entropy.bytes(16)
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child reports through the pipe
        try:
            os.write(write_end, entropy.bytes(32))
        finally:
            os._exit(0)
    os.close(write_end)
    parent = entropy.bytes(32)
    with os.fdopen(read_end, "rb") as child_out:
        child = child_out.read()
    os.waitpid(pid, 0)
    assert len(child) == 32
    assert child != parent
