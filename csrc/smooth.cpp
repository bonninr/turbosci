// The smoothing spline of scipy.interpolate.make_smoothing_spline: its banded
// matrices and what is worked out for every weight that is tried. The same
// arithmetic in the same order; the banded solves are LAPACK's.
#include <cmath>
#include <vector>

#include "arrays.h"
#include "lapack.h"
#include "lines.h"

namespace turbosci {
namespace {

using Array = py::array_t<double, py::array::c_style>;

// The coefficients of the divided difference of m places.
void differences(const double* x, i64 m, double* out) {
  for (i64 i = 0; i < m; ++i) {
    double product = 1.0;
    for (i64 k = 0; k < m; ++k)
      if (k != i) product *= x[i] - x[k];
    out[i] = 1.0 / product;
  }
}

class Smoothing {
 public:
  // basis: the four B-splines that are not 0 at each place.
  Smoothing(const Array& x, const Array& y, const Array& w, const Array& basis, const py::object& dgbsv, const py::object& dpbtrf)
      : n_(x.size()), y_(y.data(), y.data() + y.size()), design_(z(5 * n_)), penalty_(z(5 * n_)), squares_(z(4 * n_)), mixed_(z(4 * n_)), solve_(function_of<Dgbsv>(dgbsv)), factor_(function_of<Dpbtrf>(dpbtrf)) {
    if (n_ < 5 || n_ > 1 << 28 || y.size() != n_ || w.size() != n_ || basis.size() != 4 * n_) throw std::invalid_argument("turbosci: unexpected shape");
    make_design(x.data(), basis.data());
    make_penalty(x.data(), w.data());
    product(w.data(), design_.data(), squares_.data());
    product(w.data(), penalty_.data(), mixed_.data());
  }

  // The spline's coefficients for a weight, or None.
  py::object coefficients(double weight) {
    Array out(static_cast<py::ssize_t>(n_));
    if (!solve(weight, out.mutable_data())) return py::none();
    return out;
  }

  // The weight times what the penalty makes of the coefficients, and the trace;
  // None where LAPACK reports something.
  py::object at(double weight) {
    Array made(static_cast<py::ssize_t>(n_));
    double* out = made.mutable_data();
    double trace = 0.0;
    {
      const py::gil_scoped_release free;
      std::vector<double> c(z(n_));
      if (!solve(weight, c.data())) return none();
      for (i64 i = 0; i < n_; ++i) {
        double sum = 0.0;
        for (i64 j = std::max<i64>(0, i - n_ + 3); j < std::min<i64>(5, i + 3); ++j) sum += penalty_[z(j * n_ + i + 2 - j)] * c[z(i + 2 - j)];
        out[i] = weight * sum;
      }
      if (!trace_of(weight, trace)) return none();
    }
    return py::make_tuple(made, trace);
  }

 private:
  static std::size_t z(i64 i) { return static_cast<std::size_t>(i); }
  static py::object none() {
    const py::gil_scoped_acquire hold;
    return py::none();
  }

  void make_design(const double* x, const double* b) {
    const i64 n = n_;
    const auto at = [&](i64 band, i64 i) -> double& { return design_[z(band * n + (i < 0 ? n + i : i))]; };
    for (i64 band = 1; band < 4; ++band)
      for (i64 d = 0; d < n - 4; ++d) at(band, 2 + d) = b[4 * (band + d) + 3 - band];
    at(1, 1) = b[0];
    at(2, 0) = (x[2] + x[1] - 2 * x[0]) * b[0];
    at(2, 1) = b[4] + b[5];
    at(3, 0) = (x[2] - x[0]) * b[4];
    at(3, 1) = b[8];
    const double *last = b + 4 * n, *end = x + n;
    at(1, -2) = last[-12 + 2];
    at(1, -1) = (end[-1] - end[-3]) * last[-8 + 2];
    at(2, -2) = last[-8 + 1] + last[-8 + 2];
    at(2, -1) = (2 * end[-1] - end[-2] - end[-3]) * last[-4 + 3];
    at(3, -2) = last[-4 + 3];
  }

  void make_penalty(const double* x, const double* w) {
    const i64 n = n_;
    double c[5];
    const auto put = [&](i64 band, i64 i, double v) { penalty_[z(band * n + i)] = v * 6; };
    differences(x, 3, c);
    for (i64 k = 0; k < 3; ++k) put(2 + k, 0, c[k] / w[k]);
    differences(x, 4, c);
    for (i64 k = 0; k < 4; ++k) put(1 + k, 1, c[k] / w[k]);
    for (i64 j = 2; j < n - 2; ++j) {
      differences(x + j - 2, 5, c);
      const double wide = x[j + 2] - x[j - 2];
      for (i64 k = 0; k < 5; ++k) put(k, j, wide * c[k] / w[j - 2 + k]);
    }
    differences(x + n - 4, 4, c);
    for (i64 k = 0; k < 4; ++k) put(k, n - 2, -c[k] / w[n - 4 + k]);
    differences(x + n - 3, 3, c);
    for (i64 k = 0; k < 3; ++k) put(k, n - 1, c[k] / w[n - 3 + k]);
  }

  // The upper bands of X^T W Y, which is symmetric.
  void product(const double* w, const double* y, double* out) const {
    const i64 n = n_;
    std::vector<double> wy(y, y + 5 * n);
    for (i64 band = 0; band < 5; ++band)  // band - 2 below the diagonal
      for (i64 i = std::max<i64>(0, 2 - band); i < std::min(n, n + 2 - band); ++i) wy[z(band * n + i)] *= w[i + band - 2];
    for (i64 i = 0; i < n; ++i)
      for (i64 j = 0; j < std::min<i64>(n - i, 4); ++j) {
        double sum = 0.0;
        for (i64 m = 0; m < 5 - j; ++m) sum += design_[z((j + m) * n + i)] * wy[z(m * n + i + j)];
        out[(3 - j) * n + i + j] = sum;
      }
  }

  bool solve(double weight, double* c) {
    constexpr int kRows = 7;
    int n = static_cast<int>(n_), kl = 2, ku = 2, one = 1, rows = kRows, info = 0;
    std::vector<double> ab(z(kRows * n_));
    std::vector<int> pivots(z(n_));
    for (i64 i = 0; i < n_; ++i)
      for (i64 band = 0; band < 5; ++band) ab[z(i * kRows + 2 + band)] = design_[z(band * n_ + i)] + weight * penalty_[z(band * n_ + i)];
    std::copy(y_.begin(), y_.end(), c);
    for (const double v : ab)
      if (!std::isfinite(v)) return false;
    solve_(&n, &kl, &ku, &one, ab.data(), &rows, pivots.data(), c, &n, &info);
    return info == 0;
  }

  // The trace of the inverse of X^T W X + weight X^T E, of which only the
  // central bands are worked out (Hutchinson and de Hoog), times X^T W X.
  bool trace_of(double weight, double& trace) {
    int n = static_cast<int>(n_), wide = 3, rows = 4, info = 0;
    char upper = 'U';
    std::vector<double> u(z(4 * n_)), b(z(4 * (n_ + 4))), d(z(n_));
    for (i64 i = 0; i < n_; ++i)
      for (i64 band = 0; band < 4; ++band) u[z(4 * i + band)] = squares_[z(band * n_ + i)] + weight * mixed_[z(band * n_ + i)];
    for (const double v : u)
      if (!std::isfinite(v)) return false;
    factor_(&upper, &n, &wide, u.data(), &rows, &info);
    if (info != 0) return false;
    for (i64 i = 0; i < n_; ++i)
      for (i64 k = 1; k < 4 && k <= i; ++k) u[z(4 * i + 3 - k)] /= u[z(4 * (i - k) + 3)];
    for (i64 i = 0; i < n_; ++i) d[z(i)] = 1.0 / (u[z(4 * i + 3)] * u[z(4 * i + 3)]);
    for (i64 i = n_ - 1; i >= 0; --i) {
      const i64 most = std::min<i64>(3, n_ - i - 1);
      double *mine = b.data() + 4 * i, over[4] = {0, 0, 0, 0};
      const double* from = u.data() + 4 * i;
      for (i64 k = 1; k <= most; ++k) over[k] = from[4 * k + 3 - k];
      for (i64 j = most; j > 0; --j) {
        double sum = 0.0;
        for (i64 k = 1; k <= most; ++k) sum -= over[k] * mine[4 * std::max(j, k) + 3 - (k < j ? j - k : k - j)];
        mine[4 * j + 3 - j] = sum;
      }
      double sum = 0.0;
      for (i64 k = 1; k <= most; ++k) sum -= over[k] * mine[4 * k + 3 - k];
      mine[3] = sum + d[z(i)];
    }
    trace = 0.0;
    for (i64 i = 0; i < n_; ++i) {
      double sum = 0.0;
      sum += 0.0 * squares_[z(i)] * 2;
      for (i64 band = 1; band < 3; ++band) sum += b[z(4 * i + band)] * squares_[z(band * n_ + i)] * 2;
      sum += b[z(4 * i + 3)] * squares_[z(3 * n_ + i)];
      trace += sum;
    }
    return true;
  }

  i64 n_;
  std::vector<double> y_, design_, penalty_, squares_, mixed_;  // bands one after the other
  Dgbsv* solve_;
  Dpbtrf* factor_;
};

}  // namespace

void add_smooth(py::module_& m) {
  py::class_<Smoothing>(m, "Smoothing")
      .def(py::init<const Array&, const Array&, const Array&, const Array&, const py::object&, const py::object&>())
      .def("at", &Smoothing::at)
      .def("coefficients", &Smoothing::coefficients);
}

}  // namespace turbosci
