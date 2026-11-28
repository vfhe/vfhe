# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0

vfhe_c_sources += files(
    'c/src/bfv.c',
    'c/src/cggi16.c',
    'c/src/gp25.c',
    'c/src/ship.c',
)
vfhe_c_include_dirs += include_directories(
    'c/include',
)
vfhe_c_public_headers += files(
    'c/include/fhe.h',
)
vfhe_python_cdefs += files(
    'python/cdef/fhe.h',
)

install_subdir(
    'python/src/vfhe',
    install_dir: py.get_install_dir(),
)

# The Python benchmarks, installed for python -m vfhe.bench. A file left out of
# this list fails the benchmark smoke run.
py.install_sources(
    files(
        'python/bench/bench_bfv.py',
        'python/bench/bench_bootstrap.py',
        'python/bench/bench_ckks.py',
        'python/bench/bench_io.py',
    ),
    subdir: 'vfhe/bench/fhe',
)
