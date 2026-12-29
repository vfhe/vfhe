# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""`ExtensionBuilder` end to end: a caller's kernel compiled with vfhe's C, and called."""

import os
import pathlib
import subprocess
import sys

import pytest
from vfhe.util._engine import Engine
from vfhe.util.bindings import ffi  # loads the engine under test
from vfhe.util.kernels import _version

SOURCE = """\
#include <arith.h>
#include <vfhe_version.h>

#if !VFHE_VERSION_AT_LEAST(1, 2, 3) || !VFHE_VERSION_AT_LEAST(1, 1, 9) ||       \\
    !VFHE_VERSION_AT_LEAST(0, 9, 9)
#error "an older version, or the same one, is not reached"
#endif
#if VFHE_VERSION_AT_LEAST(1, 2, 4) || VFHE_VERSION_AT_LEAST(1, 3, 0) ||         \\
    VFHE_VERSION_AT_LEAST(2, 0, 0)
#error "a later version is reached"
#endif

uint64_t extension_add(uint64_t a, uint64_t b, uint64_t q)
{
    return add_modq(a, b, q);
}

uint64_t extension_version(void)
{
    return 100 * VFHE_VERSION_MAJOR + 10 * VFHE_VERSION_MINOR + VFHE_VERSION_PATCH;
}
"""

DECLARATIONS = """\
uint64_t extension_add(uint64_t a, uint64_t b, uint64_t q);
uint64_t extension_version(void);
"""

SCRIPT = """\
import sys
from vfhe.util.kernels import ExtensionBuilder
out = ExtensionBuilder(sys.argv[1:2], sys.argv[2:3]).build()
from vfhe.arith import Ring
from vfhe.util.bindings import lib
a = Ring(256, prime_size=[30]).random_element()
assert a + a == a * 2
print(lib.extension_add(20, 30, 42), lib.extension_version(), out)
"""


@pytest.mark.complete
@pytest.mark.skipif(
    "libasan" in os.environ.get("LD_PRELOAD", ""),
    reason="the compiler and the linker would run under the sanitizer",
)
def test_a_kernel_compiles_with_the_library_and_runs(tmp_path) -> None:
    """In a child process, since this one has an engine loaded already."""
    engine = Engine.active()
    assert engine is not None and ffi is not None
    build = pathlib.Path(sys.modules[engine.module].__file__ or "").parent
    snapshot = build / "kernels-src.tar.gz"
    if not snapshot.exists():
        pytest.skip("not a build tree: the smoke suite covers installs")
    # What an install adds to the source tree: the snapshot and the metadata.
    package = tmp_path / "install"
    (package / "vfhe" / "_source").mkdir(parents=True)
    (package / "vfhe" / "_source" / snapshot.name).symlink_to(snapshot)
    metadata = package / "vfhe-1.2.3.dev4.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: vfhe\nVersion: 1.2.3.dev4\n")
    (tmp_path / "mine.c").write_text(SOURCE)
    (tmp_path / "mine.h").write_text(DECLARATIONS)
    ran = subprocess.run(  # noqa: S603 - paths this test wrote
        [sys.executable, "-c", SCRIPT, tmp_path / "mine.c", tmp_path / "mine.h"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(package), *filter(None, sys.path)]),
            "VFHE_BUILD_DIR": str(tmp_path / "cache"),
            "VFHE_ENGINE": engine.value,
        },
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    total, version, out = ran.stdout.split()
    assert (total, version) == ("8", "123")
    assert pathlib.Path(out).is_relative_to(tmp_path / "cache")


def test_an_unknown_version_is_an_error_to_include(tmp_path) -> None:
    _version.write(tmp_path, "unknown")
    assert (tmp_path / "vfhe_version.h").read_text().startswith("#error")


def test_an_unchanged_version_header_is_left_alone(tmp_path) -> None:
    header = tmp_path / "vfhe_version.h"
    _version.write(tmp_path, "1.2.3")
    os.utime(header, (1, 1))
    _version.write(tmp_path, "1.2.3")
    assert header.stat().st_mtime == 1
    _version.write(tmp_path, "1.3.0")
    assert "VFHE_VERSION_MINOR 3" in header.read_text()
