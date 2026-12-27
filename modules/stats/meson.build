# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0

vfhe_c_sources += files(
    'c/src/centered_binomial.c',
    'c/src/discrete_gaussian.c',
    'c/src/discrete_gaussian_rejection.c',
    'c/src/distribution.c',
)
vfhe_c_include_dirs += include_directories(
    'c/include',
)
vfhe_c_public_headers += files(
    'c/include/stats.h',
)
vfhe_c_unit_tests += files(
    'c/test/unit/test_centered_binomial.c',
    'c/test/unit/test_discrete_gaussian.c',
    'c/test/unit/test_discrete_gaussian_rejection.c',
)
vfhe_python_cdefs += files(
    'python/cdef/stats.h',
)

install_subdir(
    'python/src/vfhe',
    install_dir: py.get_install_dir(),
)
