# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0

vfhe_c_sources += files(
    'c/src/rscode_rns.c',
    'c/src/rscode_field.c',
)
vfhe_c_include_dirs += include_directories(
    'c/include',
)
vfhe_c_public_headers += files(
    'c/include/rscode.h',
)
vfhe_python_cdefs += files(
    'python/cdef/polycom.h',
)

install_subdir(
    'python/src/vfhe',
    install_dir: py.get_install_dir(),
)

# The Python benchmarks, installed for python -m vfhe.bench. A file left out of
# this list fails the benchmark smoke run.
py.install_sources(
    files(
        'python/bench/bench_basefold.py',
        'python/bench/bench_batchfold.py',
    ),
    subdir: 'vfhe/bench/polycom',
)
