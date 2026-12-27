<!-- SPDX-FileCopyrightText: 2026 The vfhe authors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# vfhe.stats

Probability distributions over the integers with their samplers, and the
statistics and tests to measure samples with.

## Distributions and samplers

A sampler turns uniform bytes into integers that follow its distribution.
The bytes come from `vfhe.crypto`, the library's only source of randomness.
They are taken from the entropy stream, or from the byte stream of a seed. The
same seed gives the same integers on every engine and platform. The native
samplers are declared in `c/include/stats.h`.

In Python a distribution is an immutable object
(`python/src/vfhe/stats/distributions.py`). It has:

- `variance` and `standard_deviation`;
- `bound`, the largest absolute value of a sample, or `None` when there is
  no largest one;
- `pmf(value)`, the probability of one value;
- `probabilities()`, a dictionary from each value to its probability;
- `sample(count, seed=None)`, which draws a list of samples;
- `as_native()`, the form the native samplers read (`IntegerDistribution` in
  `stats.h`). `UniformTernary` has none.

The distributions are:

| class | distribution | sampler |
| --- | --- | --- |
| `DiscreteGaussian(sigma)` | probability proportional to `exp(-k^2 / (2 sigma^2))` | native, constant time with or without a seed; reads 16 bytes per sample and all of a table computed for `sigma` at 127 bits; for `sigma` up to 52 |
| `DiscreteGaussian(sigma)`, `sigma` above 52 | the same distribution | native, by rejection from a fixed base Gaussian [DDLL13, HPRR20]: the cost does not grow with `sigma`, any float `sigma`, samples of any size; constant time apart from the number of rejections, which is independent of the samples |
| `CenteredBinomial(eta)` | sum of `eta` uniform bits minus the sum of `eta` others; variance `eta / 2` | native, constant time with or without a seed; reads `2 eta` bits per sample; for `eta` 2 and 3, `SamplePolyCBD` of ML-KEM |
| `UniformTernary()` | uniform on `{-1, 0, 1}` | uniform integers below 3 from `vfhe.crypto`, by rejection, minus one; native |
| `RoundedGaussian(sigma)` | a Gaussian rounded to the nearest integer | Box-Muller in double precision; not constant time, takes no seed |

A distribution that its variance determines can be built from the variance.
For example, `CenteredBinomial(var=10.5)` is `CenteredBinomial(21)`.

## Descriptive statistics

`descriptive.py` has `mean`, `mean_square`, `variance`, `infinity_norm` and
`log2_root_mean_square`. Each takes a sequence of integers of any size. The
results are exact, except for `log2_root_mean_square`, which returns a float.

## Goodness of fit

`chi_square_test(counts, probabilities)` in `goodness_of_fit.py` is Pearson's
chi-square test of observed counts against a distribution. The `p_value` of
its result is the probability that samples of the distribution fit it this
badly or worse. A correct sampler therefore fails the test below about once in
`10^9` runs:

```python
from collections import Counter
from vfhe.stats import CenteredBinomial, chi_square_test

law = CenteredBinomial(21)
result = chi_square_test(Counter(law.sample(1 << 16)), law.probabilities())
assert result.p_value > 1e-9
```
