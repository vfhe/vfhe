# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Writes ``vfhe_version.h``, the header that gives the caller's kernels vfhe's version."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib

_KNOWN = """\
/* The version of vfhe this extension is compiled with. A pre-release, such as
   1.2.0.dev0, has the numbers of the release it leads to. */
#ifndef VFHE_VERSION_H
#define VFHE_VERSION_H

#define VFHE_VERSION_MAJOR {0}
#define VFHE_VERSION_MINOR {1}
#define VFHE_VERSION_PATCH {2}

/* Whether the version is at least major.minor.patch; usable in #if. */
#define VFHE_VERSION_AT_LEAST(major, minor, patch)                              \\
    (VFHE_VERSION_MAJOR > (major) ||                                            \\
     (VFHE_VERSION_MAJOR == (major) &&                                          \\
      (VFHE_VERSION_MINOR > (minor) ||                                          \\
       (VFHE_VERSION_MINOR == (minor) && VFHE_VERSION_PATCH >= (patch)))))

#endif
"""

_UNKNOWN = """\
#error "vfhe is not installed as a package, so its version is unknown"
"""


def write(directory: pathlib.Path, version: str) -> None:
    """Writes ``directory/vfhe_version.h`` for `version`, as `_sources.version` returns it.

    Including the header is an error when the version is unknown. The file is
    rewritten only when its text changes, so an unchanged one recompiles nothing.
    """
    numbers = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    text = _KNOWN.format(*numbers.groups()) if numbers else _UNKNOWN
    path = directory / "vfhe_version.h"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
