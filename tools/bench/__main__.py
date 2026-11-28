# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Runs the benchmarks, or with ``compare`` first, compares two results files.

    python -m vfhe.bench [run.py's options]
    python -m vfhe.bench compare OLD.jsonl NEW.jsonl
"""

import sys
from pathlib import Path

# The runner and the harness import each other by file name, as in tools/bench.
sys.path.insert(0, str(Path(__file__).resolve().parent))

if sys.argv[1:2] == ["compare"]:
    import compare

    raise SystemExit(compare.main(sys.argv[2:]))

import run

raise SystemExit(run.main())
