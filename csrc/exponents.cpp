// Around the exponentials of numpy: the rows of scipy.special's logsumexp and
// softmax before and after them. And the function of Rosenbrock.
#include <cmath>
#include <limits>

#include "arrays.h"
#include "lines.h"
#include "pairwise.h"

namespace turbosci {
namespace {

bool usable(const py::array& x) { return x.ndim() == 2 && is_type<double>(x) && plain(x); }

double row_sum(const double* x, i64 n) {
  return 0.0 + halves(0, n, [x](i64 lo, i64 count) { return block_sum(lo, count, [x](i64 i) { return x[i]; }); });
}

// Each row less its highest number, and that number. With `count`, how often
// it is there, and minus infinity where it was. False with a NaN or infinity.
bool below_highest(const py::array& x, py::array& out, py::array& highest, const py::object& count) {
  if (!usable(x) || !usable(out) || !usable(highest) || out.size() != x.size() || highest.size() != x.shape(0)) return false;
  const i64 rows = x.shape(0), n = x.shape(1);
  const auto* from = static_cast<const double*>(x.data());
  auto *to = static_cast<double*>(out.mutable_data()), *top = static_cast<double*>(highest.mutable_data());
  double* many = nullptr;
  if (!count.is_none()) many = static_cast<double*>(count.cast<py::array>().mutable_data());
  const py::gil_scoped_release free;
  std::atomic<bool> fine{true};
  ranges(rows, parts(rows, rows * n), [&](i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r) {
      const double* a = from + r * n;
      double most = a[0], any = 0.0;
      for (i64 i = 0; i < n; ++i) {
        most = a[i] > most ? a[i] : most;
        any += a[i] - a[i];
      }
      if (any != 0.0) fine = false;  // a NaN or an infinity
      top[r] = most;
      double* o = to + r * n;
      if (!many) {
        for (i64 i = 0; i < n; ++i) o[i] = a[i] - most;
        continue;
      }
      double equal = 0;
      for (i64 i = 0; i < n; ++i) {
        const bool same = a[i] == most;
        equal += same;
        o[i] = same ? -std::numeric_limits<double>::infinity() : a[i] - most;
      }
      many[r] = equal;
    }
  });
  return fine;
}
// The sum of each row, divided by a number for the row if there are such.
bool row_sums(const py::array& x, const py::object& by, py::array& out) {
  if (!usable(x) || !usable(out) || out.size() != x.shape(0)) return false;
  const i64 rows = x.shape(0), n = x.shape(1);
  const auto* from = static_cast<const double*>(x.data());
  auto* to = static_cast<double*>(out.mutable_data());
  const double* divide = by.is_none() ? nullptr : static_cast<const double*>(by.cast<py::array>().data());
  const py::gil_scoped_release free;
  ranges(rows, parts(rows, rows * n), [&](i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r) {
      const double sum = row_sum(from + r * n, n);
      to[r] = divide && sum != 0 ? sum / divide[r] : sum;
    }
  });
  return true;
}
// Each row divided by its sum, in place.
bool rows_by_sum(py::array& x) {
  if (!usable(x)) return false;
  const i64 rows = x.shape(0), n = x.shape(1);
  auto* to = static_cast<double*>(x.mutable_data());
  const py::gil_scoped_release free;
  ranges(rows, parts(rows, rows * n), [&](i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r) {
      const double sum = row_sum(to + r * n, n);
      for (i64 i = 0; i < n; ++i) to[r * n + i] /= sum;
    }
  });
  return true;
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

}  // namespace

void add_exponents(py::module_& m) {
  m.def("below_highest", &below_highest, py::arg("x"), py::arg("out").noconvert(), py::arg("highest").noconvert(), py::arg("count"));
  m.def("row_sums", &row_sums, py::arg("x"), py::arg("by"), py::arg("out").noconvert());
  m.def("rows_by_sum", &rows_by_sum, py::arg("x").noconvert());
  m.def("rosen", &rosen, py::arg("x").noconvert());
}

}  // namespace turbosci
