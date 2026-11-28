# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0

install_subdir(
    'python/src/vfhe',
    install_dir: py.get_install_dir(),
)

# The Python benchmarks, installed for python -m vfhe.bench. A file left out of
# this list fails the benchmark smoke run.
py.install_sources(
    files(
        'python/bench/bench_circuit.py',
    ),
    subdir: 'vfhe/bench/circuit',
)
