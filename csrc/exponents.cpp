// Around the exponentials of numpy: the rows of scipy.special's logsumexp and
// softmax before and after them. And small sums: of the function of Rosenbrock,
// of Simpson's rule.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "held.h"
#include "lines.h"
#include "pairwise.h"

namespace turbosci {
namespace {

constexpr double kLess = -std::numeric_limits<double>::infinity();

bool usable(const py::array& x) { return x.ndim() == 2 && is_type<double>(x) && plain(x); }

double row_sum(const double* x, i64 n) {
  return 0.0 + halves(0, n, [x](i64 lo, i64 count) { return block_sum(lo, count, [x](i64 i) { return x[i]; }); });
}
// The highest of n numbers. `fine` becomes false with a NaN or an infinity.
TURBO_INLINE double highest_of(const double* a, i64 n, bool& fine) {
  double most = a[0], any = 0.0;
  for (i64 i = 0; i < n; ++i) {
    most = a[i] > most ? a[i] : most;
    any += a[i] - a[i];
  }
  fine &= any == 0.0;
  return most;
}

// The numbers of a line of sums: next to each other, or `lines` side by side
// with those of the other lines, as in an array of Fortran's order. numpy adds
// up the latter one after the other.
constexpr i64 kSide = 256;

// Each line less its highest number, and that number. With `count`, how often
// it is there, and minus infinity where it was. False with a NaN or infinity.
TURBO_CLONES bool less_highest(const double* from, i64 lines, i64 n, bool side, double* to, double* top, double* many, i64 lo, i64 hi) {
  bool fine = true;
  if (!side) {
    for (i64 r = lo; r < hi; ++r) {
      const double* a = from + r * n;
      double* o = to + r * n;
      const double most = top[r] = highest_of(a, n, fine);
      double equal = 0;
      for (i64 i = 0; i < n; ++i) {
        const bool same = many && a[i] == most;
        equal += same ? 1.0 : 0.0;
        o[i] = same ? kLess : a[i] - most;
      }
      if (many) many[r] = equal;
    }
    return fine;
  }
  double any[kSide] = {};
  const i64 m = hi - lo;
  std::copy_n(from + lo, m, top + lo);
  for (i64 i = 0; i < n; ++i) {
    const double* a = from + i * lines + lo;
    for (i64 r = 0; r < m; ++r) top[lo + r] = a[r] > top[lo + r] ? a[r] : top[lo + r], any[r] += a[r] - a[r];
  }
  for (i64 r = 0; r < m; ++r) fine &= any[r] == 0.0;
  if (many) std::fill_n(many + lo, m, 0.0);
  for (i64 i = 0; i < n; ++i) {
    const double *a = from + i * lines + lo, *most = top + lo;
    double* o = to + i * lines + lo;
    if (!many) {
      for (i64 r = 0; r < m; ++r) o[r] = a[r] - most[r];
      continue;
    }
    double* equal = many + lo;
    for (i64 r = 0; r < m; ++r) {
      equal[r] += a[r] == most[r] ? 1.0 : 0.0;
      o[r] = a[r] == most[r] ? kLess : a[r] - most[r];
    }
  }
  return fine;
}
TURBO_CLONES void sums(const double* x, i64 lines, i64 n, bool side, double* to, i64 lo, i64 hi) {
  if (!side) {
    for (i64 r = lo; r < hi; ++r) to[r] = row_sum(x + r * n, n);
    return;
  }
  std::copy_n(x + lo, hi - lo, to + lo);
  for (i64 i = 1; i < n; ++i)
    for (i64 r = lo; r < hi; ++r) to[r] += x[i * lines + r];
}
TURBO_CLONES void divide(double* x, i64 lines, i64 n, bool side, const double* by, i64 lo, i64 hi) {
  if (side) {
    for (i64 i = 0; i < n; ++i)
      for (i64 r = lo; r < hi; ++r) x[i * lines + r] /= by[r];
  } else {
    for (i64 r = lo; r < hi; ++r)
      for (i64 i = 0; i < n; ++i) x[r * n + i] /= by[r];
  }
}

// f(lo, hi) for the lines, on threads; a few at a time.
template <class F>
void lines_of(i64 lines, i64 n, bool side, F&& f) {
  ranges(lines, parts(lines, lines * n), [&](i64 lo, i64 hi) {
    if (!side) return f(lo, hi);
    for (; lo < hi; lo += kSide) f(lo, std::min(hi, lo + kSide));
  });
}

bool below_highest(const py::array& x, bool side, py::array& out, py::array& highest, const py::object& count) {
  if (!usable(x) || !usable(out) || !usable(highest) || out.size() != x.size()) return false;
  const i64 lines = x.shape(side), n = x.shape(!side);
  if (highest.size() != lines) return false;
  const auto* from = static_cast<const double*>(x.data());
  auto *to = static_cast<double*>(out.mutable_data()), *top = static_cast<double*>(highest.mutable_data());
  double* many = nullptr;
  if (!count.is_none()) many = static_cast<double*>(count.cast<py::array>().mutable_data());
  const py::gil_scoped_release free;
  std::atomic<bool> fine{true};
  lines_of(lines, n, side, [&](i64 lo, i64 hi) {
    if (!less_highest(from, lines, n, side, to, top, many, lo, hi)) fine = false;
  });
  return fine;
}
// The sum of each line, divided by a number for the line.
bool line_sums(const py::array& x, bool side, const py::array& by, py::array& out) {
  if (!usable(x) || !usable(out) || out.size() != x.shape(side) || by.size() != out.size()) return false;
  const i64 lines = x.shape(side), n = x.shape(!side);
  const auto *from = static_cast<const double*>(x.data()), *count = static_cast<const double*>(by.data());
  auto* to = static_cast<double*>(out.mutable_data());
  const py::gil_scoped_release free;
  lines_of(lines, n, side, [&](i64 lo, i64 hi) {
    sums(from, lines, n, side, to, lo, hi);
    for (i64 r = lo; r < hi; ++r) to[r] = to[r] == 0 ? to[r] : to[r] / count[r];
  });
  return true;
}
// Each line divided by its sum, in place.
bool lines_by_sum(py::array& x, bool side) {
  if (!usable(x)) return false;
  const i64 lines = x.shape(side), n = x.shape(!side);
  auto* to = static_cast<double*>(x.mutable_data());
  const py::gil_scoped_release free;
  const Held sum(lines);
  lines_of(lines, n, side, [&](i64 lo, i64 hi) {
    sums(to, lines, n, side, sum.get(), lo, hi);
    divide(to, lines, n, side, sum.get(), lo, hi);
  });
  return true;
}

// The trial of differential evolution's best1bin: the best member and a part
// of the difference of two others, where a number is below `rate` and at one
// place anyhow; else the member itself.
void evolved(const py::array& population, i64 candidate, i64 a, i64 b, double scale, const py::array& numbers, double rate, i64 anyhow, py::array& out) {
  const i64 members = population.ndim() == 2 ? population.shape(0) : 0, n = members ? population.shape(1) : 0;
  if (!usable(population) || !is_type<double>(numbers) || !is_type<double>(out) || !plain(numbers) || !plain(out) || numbers.size() != n || out.size() != n || std::min({candidate, a, b, anyhow}) < 0 ||
      std::max({candidate, a, b}) >= members || anyhow >= n)
    throw py::value_error("not a population");
  const auto *all = static_cast<const double*>(population.data()), *drawn = static_cast<const double*>(numbers.data());
  auto* to = static_cast<double*>(out.mutable_data());
  for (i64 i = 0; i < n; ++i) to[i] = drawn[i] < rate || i == anyhow ? all[i] + scale * (all[a * n + i] - all[b * n + i]) : all[candidate * n + i];
}
// Whether all numbers are from 0 to 1, or NaN.
bool are_shares(const py::array& x) {
  if (!is_type<double>(x) || !plain(x)) return false;
  const auto* a = static_cast<const double*>(x.data());
  bool out = false;
  for (i64 i = 0; i < x.size(); ++i) out |= a[i] > 1 || a[i] < 0;
  return !out;
}

// NaN if it is not a line of numbers for this.
double rosen(const py::array& x) {
  if (x.ndim() != 1 || !is_type<double>(x) || x.size() < 2) return std::numeric_limits<double>::quiet_NaN();
  const auto* p = static_cast<const char*>(x.data());
  const i64 step = x.strides(0);
  const auto at = [&](i64 i) {
    double v;
    std::memcpy(&v, p + i * step, sizeof v);
    return v;
  };
  return 0.0 + halves(0, x.size() - 1, [&](i64 lo, i64 n) {
           return block_sum(lo, n, [&](i64 i) {
             const double a = at(i), b = at(i + 1) - a * a, c = 1 - a;
             return 100.0 * (b * b) + c * c;
           });
         });
}

// The sum of block(lo, n) for a long line, in numpy's order, with parts of it
// on threads.
template <class Block>
double long_sum(i64 n, const Block& block) {
  constexpr i64 kPart = i64{1} << 13;
  if (n <= 2 * kPart) return 0.0 + halves(0, n, block);
  std::vector<i64> at, count;
  const auto cut = [&](const auto& self, i64 lo, i64 m) -> void {
    if (m <= kPart) return at.push_back(lo), count.push_back(m);
    i64 half = m / 2;
    half -= half % 8;
    self(self, lo, half), self(self, lo + half, m - half);
  };
  cut(cut, 0, n);
  std::vector<double> made(at.size());
  const i64 many = static_cast<i64>(at.size());
  ranges(many, parts(many, n * 8), [&](i64 lo, i64 hi) {
    for (i64 k = lo; k < hi; ++k) made[static_cast<std::size_t>(k)] = halves(at[static_cast<std::size_t>(k)], count[static_cast<std::size_t>(k)], block);
  });
  std::size_t next = 0;
  const auto add = [&](const auto& self, i64 m) -> double {
    if (m <= kPart) return made[next++];
    i64 half = m / 2;
    half -= half % 8;
    const double a = self(self, half);
    return a + self(self, m - half);
  };
  return 0.0 + add(add, n);
}

// scipy's terms of Simpson's rule for places x, and for equal steps.
TURBO_CLONES double simpson_places(const double* y, const double* x, i64 lo, i64 n) {
  return block_sum(lo, n, [=](i64 k) TURBO_LAMBDA {
    const double a = x[2 * k + 1] - x[2 * k], b = x[2 * k + 2] - x[2 * k + 1], sum = a + b, product = a * b;
    const double by = b != 0 ? a / b : 0.0, back = by != 0 ? 1.0 / by : 0.0, middle = product != 0 ? sum / product : 0.0;
    return sum / 6.0 * (y[2 * k] * (2.0 - back) + y[2 * k + 1] * (sum * middle) + y[2 * k + 2] * (2.0 - by));
  });
}
TURBO_CLONES double simpson_steps(const double* y, i64 lo, i64 n) {
  return block_sum(lo, n, [=](i64 k) TURBO_LAMBDA { return y[2 * k] + 4.0 * y[2 * k + 1] + y[2 * k + 2]; });
}
// The sum over the first `terms` pairs of steps; NaN if left undone.
double simpson(const py::array& y, const py::object& x, i64 terms) {
  constexpr double kNone = std::numeric_limits<double>::quiet_NaN();
  if (y.ndim() != 1 || !is_type<double>(y) || !plain(y) || terms < 1 || 2 * terms + 1 > y.size()) return kNone;
  const auto* a = static_cast<const double*>(y.data());
  if (x.is_none()) {
    const py::gil_scoped_release free;
    return long_sum(terms, [=](i64 lo, i64 n) { return simpson_steps(a, lo, n); });
  }
  const auto places = x.cast<py::array>();
  if (places.ndim() != 1 || !is_type<double>(places) || !plain(places) || places.size() != y.size()) return kNone;
  const auto* b = static_cast<const double*>(places.data());
  const py::gil_scoped_release free;
  return long_sum(terms, [=](i64 lo, i64 n) { return simpson_places(a, b, lo, n); });
}

}  // namespace

void add_exponents(py::module_& m) {
  m.def("below_highest", &below_highest, py::arg("x"), py::arg("side"), py::arg("out").noconvert(), py::arg("highest").noconvert(), py::arg("count"));
  m.def("line_sums", &line_sums, py::arg("x"), py::arg("side"), py::arg("by"), py::arg("out").noconvert());
  m.def("lines_by_sum", &lines_by_sum, py::arg("x").noconvert(), py::arg("side"));
  m.def("evolved", &evolved, py::arg("population"), py::arg("candidate"), py::arg("a"), py::arg("b"), py::arg("scale"), py::arg("numbers"), py::arg("rate"), py::arg("anyhow"), py::arg("out").noconvert());
  m.def("are_shares", &are_shares, py::arg("x"));
  m.def("simpson", &simpson, py::arg("y"), py::arg("x"), py::arg("terms"));
  m.def("rosen", &rosen, py::arg("x").noconvert());
}

}  // namespace turbosci
