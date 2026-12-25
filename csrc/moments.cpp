// Central moments along an axis, in the order of numpy's sums: halves and
// blocks where the axis is the last one, else one by one.
#include <cmath>
#include <vector>

#include "arrays.h"
#include "lines.h"
#include "pairwise.h"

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

double other_block(const double* x, double center, double order, i64 lo, i64 n, double* widest) {
  double held[128];
  for (i64 i = 0; i < n; ++i) {
    const double d = x[lo + i] - center;
    *widest = std::max(*widest, std::abs(d));
    held[i] = std::pow(d, order);
  }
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
    to[line] = sum / static_cast<double>(s.n);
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
        std::fill_n(sum, many, -0.0);
        std::fill_n(widest, many, 0.0);
        for (i64 i = 0; i < s.n; ++i, p += s.inner)
          for (i64 k = 0; k < many; ++k) {
            const double d = p[k] - c[line + k];
            widest[k] = std::max(widest[k], std::abs(d));
            sum[k] += order == 2 ? d * d : std::pow(d, order);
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
