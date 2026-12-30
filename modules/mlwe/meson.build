# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0

vfhe_c_sources += files(
    'c/src/gadget_generic.c',
    'c/src/gadget_rns.c',
    'c/src/keyswitch.c',
    'c/src/keyswitch_batch.c',
    'c/src/keyswitch_rns.c',
    'c/src/lwe.c',
    'c/src/mgsw.c',
    'c/src/mlwe.c',
    'c/src/mlwe_rns.c',
    'c/src/multiply_plain.c',
    'c/src/rational_division.c',
    'c/src/rns_rows.c',
)
vfhe_c_include_dirs += include_directories(
    'c/include',
)
vfhe_c_public_headers += files(
    'c/include/mlwe.h',
    'c/include/rns-rlwe.h',
)
vfhe_python_cdefs += files(
    'python/cdef/mlwe.h',
)

install_subdir(
    'python/src/vfhe',
    install_dir: py.get_install_dir(),
)

# The Python benchmarks, installed for python -m vfhe.bench. A file left out of
# this list fails the benchmark smoke run.
py.install_sources(
    files(
        'python/bench/bench_mlwe.py',
    ),
    subdir: 'vfhe/bench/mlwe',
)
