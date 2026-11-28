# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""vfhe's benchmark runner, installed with the library.

``python -m vfhe.bench`` runs every module's Python benchmarks on the engines
this CPU runs and writes the results to ``results/bench/`` under the current
directory; it takes the options of ``tools/bench/run.py`` in a checkout.
``python -m vfhe.bench compare OLD.jsonl NEW.jsonl`` sets two results files
side by side. The C benchmarks run from a checkout only.
"""
