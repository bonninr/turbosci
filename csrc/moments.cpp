// Central moments along an axis, in the order of numpy's sums: halves and
// blocks where the axis is the last one, else one by one.
#include <cmath>
#include <vector>

#include "arrays.h"
#include "lines.h"
#include "pairwise.h"

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace turbosci {
namespace {

// Sums of (x - center)^order for a block, and the largest |x - center|.
TURBO_CLONES double second_block(const double* x, double center, i64 lo, i64 n, double* widest) {
  double most[4] = {*widest, *widest, *widest, *widest};
  const double* p = x + lo;
  i64 i = 0;
  for (; i + 4 <= n; i += 4)
    for (i64 k = 0; k < 4; ++k) {
      const double d = std::abs(p[i + k] - center);
      most[k] = d > most[k] ? d : most[k];
    }
  for (; i < n; ++i) most[0] = std::max(most[0], std::abs(p[i] - center));
  *widest = std::max(std::max(most[0], most[1]), std::max(most[2], most[3]));
  return block_sum(lo, n, [=](i64 at) TURBO_LAMBDA {
    const double d = x[at] - center;
    return d * d;
  });
}

#if defined(__x86_64__) && defined(__GNUC__) && defined(__GLIBC__)
#define TURBOSCI_POWERS
// d^3 or d^4 of four numbers in twice the precision, and bits that say which
// of the rounded results may differ from pow's. Its error is below 0.55 units
// in the last place (glibc's bound is 0.54), so where the exact power is within
// 0.45 units of the nearest number, pow gives that one.
__attribute__((target("avx2,fma"))) TURBO_INLINE int powers4(__m256d d, bool fourth, __m256d* out) {
  const __m256d p = _mm256_mul_pd(d, d), e = _mm256_fmsub_pd(d, d, p);
  const __m256d q = fourth ? p : d, h = _mm256_mul_pd(p, q);
  const __m256d rest = _mm256_add_pd(_mm256_fmsub_pd(p, q, h), _mm256_mul_pd(fourth ? _mm256_add_pd(e, e) : e, q));
  const __m256d r = _mm256_add_pd(h, rest), t = _mm256_sub_pd(rest, _mm256_sub_pd(r, h));
  const __m256d minus = _mm256_set1_pd(-0.0), size = _mm256_andnot_pd(minus, r);
  const __m256d power = _mm256_and_pd(r, _mm256_castsi256_pd(_mm256_set1_epi64x(0x7ff0000000000000)));
  __m256d good = _mm256_cmp_pd(_mm256_andnot_pd(minus, t), _mm256_mul_pd(power, _mm256_set1_pd(0.45 * 0x1p-52)), _CMP_LT_OQ);
  good = _mm256_and_pd(good, _mm256_cmp_pd(size, power, _CMP_NEQ_OQ));
  good = _mm256_and_pd(good, _mm256_and_pd(_mm256_cmp_pd(size, _mm256_set1_pd(1e-250), _CMP_GT_OQ), _mm256_cmp_pd(size, _mm256_set1_pd(1e300), _CMP_LT_OQ)));
  *out = r;
  return ~_mm256_movemask_pd(good) & 15;
}
__attribute__((target("avx2,fma"))) void powers_twice(const double* d, i64 n, double order, double* out) {
  const bool fourth = order == 4;
  i64 i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d made;
    const int odd = powers4(_mm256_loadu_pd(d + i), fourth, &made);
    _mm256_storeu_pd(out + i, made);
    for (int k = 0; odd >> k; ++k)
      if (odd >> k & 1) out[i + k] = std::pow(d[i + k], order);
  }
  for (; i < n; ++i) out[i] = std::pow(d[i], order);
}
#endif

// out[i] = pow(d[i], order); d and out are apart.
void powers_of(const double* d, i64 n, double order, double* out) {
#ifdef TURBOSCI_POWERS
  static const bool there = (__builtin_cpu_init(), __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
  if (there && (order == 3 || order == 4)) return powers_twice(d, n, order, out);
#endif
  for (i64 i = 0; i < n; ++i) out[i] = std::pow(d[i], order);
}

TURBO_CLONES void differences(const double* x, double center, i64 n, double* to, double* widest) {
  double most[4] = {*widest, *widest, *widest, *widest};
  i64 i = 0;
  for (; i + 4 <= n; i += 4)
    for (i64 k = 0; k < 4; ++k) {
      const double d = x[i + k] - center, size = std::abs(d);
      to[i + k] = d;
      most[k] = size > most[k] ? size : most[k];
    }
  for (; i < n; ++i) to[i] = x[i] - center, most[0] = std::max(most[0], std::abs(to[i]));
  *widest = std::max(std::max(most[0], most[1]), std::max(most[2], most[3]));
}

double other_block(const double* x, double center, double order, i64 lo, i64 n, double* widest) {
  double d[128], held[128];
  differences(x + lo, center, n, d, widest);
  powers_of(d, n, order, held);
  return block_sum(0, n, [&](i64 at) TURBO_LAMBDA { return held[at]; });
}

struct Shape {
  i64 outer = 1, n = 0, inner = 1;
};

// The mean of (x - center)^order along an axis. 0: right; 1: scipy is to warn
// of numbers that are nearly the same; 2: not for us, or not finite.
int central_moment(const py::array& x, int axis, const py::array_t<double, py::array::c_style>& center, double order, py::array_t<double, py::array::c_style>& out) {
  if (!is_type<double>(x) || !plain(x) || axis < 0 || axis >= x.ndim()) return 2;
  Shape s;
  for (int k = 0; k < x.ndim(); ++k)
    if (k != axis) (k < axis ? s.outer : s.inner) *= x.shape(k);
  s.n = x.shape(axis);
  const i64 lines = s.outer * s.inner;
  if (center.size() != lines || out.size() != lines || !out.writeable()) return 2;
  const auto* a = static_cast<const double*>(x.data());
  const double* c = center.data();
  double* to = out.mutable_data();
  std::atomic<bool> close{false}, odd{false};
  const auto check = [&](double sum, double widest, i64 line) {
    to[line] = (0.0 + sum) / static_cast<double>(s.n);  // numpy starts at 0
    if (!std::isfinite(to[line])) odd = true;
    if (s.n > 1 && widest / std::abs(c[line]) < std::numeric_limits<double>::epsilon() * 10) close = true;
  };
  const i64 work = x.size() * (order == 2 ? 1 : 16);
  const py::gil_scoped_release free;
  if (s.inner == 1) {
    ranges(lines, parts(lines, work), [&](i64 lo, i64 hi) {
      for (i64 l = lo; l < hi; ++l) {
        double widest = 0;
        const double* row = a + l * s.n;
        const double sum = order == 2 ? halves(0, s.n, [&](i64 at, i64 n) { return second_block(row, c[l], at, n, &widest); })
                                      : halves(0, s.n, [&](i64 at, i64 n) { return other_block(row, c[l], order, at, n, &widest); });
        check(sum, widest, l);
      }
    });
  } else {
    // A few columns at a time, down all rows.
    constexpr i64 kColumns = 64;
    const i64 groups = (s.inner + kColumns - 1) / kColumns, all = s.outer * groups;
    ranges(all, parts(all, work), [&](i64 lo, i64 hi) {
      double sum[kColumns], widest[kColumns];
      for (i64 g = lo; g < hi; ++g) {
        const i64 first = g % groups * kColumns, many = std::min(kColumns, s.inner - first), line = g / groups * s.inner + first;
        const double* p = a + g / groups * s.n * s.inner + first;
        std::fill_n(sum, many, 0.0);
        std::fill_n(widest, many, 0.0);
        double d[kColumns], held[kColumns];
        for (i64 i = 0; i < s.n; ++i, p += s.inner) {
          for (i64 k = 0; k < many; ++k) {
            d[k] = p[k] - c[line + k];
            widest[k] = std::max(widest[k], std::abs(d[k]));
          }
          if (order == 2)
            for (i64 k = 0; k < many; ++k) sum[k] += d[k] * d[k];
          else {
            powers_of(d, many, order, held);
            for (i64 k = 0; k < many; ++k) sum[k] += held[k];
          }
        }
        for (i64 k = 0; k < many; ++k) check(sum[k], widest[k], line + k);
      }
    });
  }
  return odd ? 2 : close ? 1 : 0;
}

}  // namespace

void add_moments(py::module_& m) { m.def("central_moment", &central_moment, py::arg("x"), py::arg("axis"), py::arg("center"), py::arg("order"), py::arg("out").noconvert()); }

}  // namespace turbosci
