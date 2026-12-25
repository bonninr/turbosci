// Radial basis functions through the nearest points of each place: the
// systems of scipy's RBFInterpolator (interpolate/_rbfinterp_pythran.py),
// built and solved side by side, by the LAPACK of scipy.
#include <atomic>
#include <cmath>
#include <vector>

#include "arrays.h"
#include "held.h"
#include "lapack.h"
#include "lines.h"

namespace turbosci {
namespace {

using Dsysv = void(char* uplo, int* n, int* nrhs, double* a, int* lda, int* pivots, double* b, int* ldb, double* work, int* lwork, int* info);

double kernel(int which, double r) {
  switch (which) {
    case 0: return -r;
    case 1: return r == 0 ? 0.0 : r * r * std::log(r);
    case 2: return r * r * r;
    case 3: return -(r * r * (r * r) * r);
    case 4: return -std::sqrt(r * r + 1);
    case 5: return 1 / std::sqrt(r * r + 1);
    case 6: return 1 / (r * r + 1);
    default: return std::exp(-(r * r));
  }
}
double apart(const double* a, const double* b, i64 d) {
  double sum = 0;
  for (i64 i = 0; i < d; ++i) {
    const double x = a[i] - b[i];
    sum += x * x;
  }
  return std::sqrt(sum);
}
double monomial(const double* x, const i64* powers, i64 d) {
  double made = 1;
  for (i64 i = 0; i < d; ++i)  // powers of 0, 1 and 2
    if (powers[i]) made *= powers[i] == 1 ? x[i] : x[i] * x[i];
  return made;
}

using Numbers = py::array_t<double, py::array::c_style>;
using Places = py::array_t<i64, py::array::c_style>;

// For group g with the points members[g], and the places order[start[g]] up to
// start[g + 1]: what its coefficients are (right sides after each other) and
// the rows of values that belong to them. False if left undone.
bool systems(const Numbers& x, const Numbers& y, const Numbers& d, const Numbers& smoothing, int which, double epsilon, const Places& powers, const Places& members,
             const Places& start, const Places& order, const py::object& dsysv, py::array& vectors, py::array& coefficients) {
  const i64 dims = y.shape(1), groups = members.shape(0), p = members.shape(1), r = powers.shape(0), n = p + r, sides = d.shape(1);
  if (groups < 1 || x.shape(1) != dims || vectors.size() != x.shape(0) * n || coefficients.size() != groups * sides * n || start.size() != groups + 1) return false;
  auto* solve = function_of<Dsysv>(dsysv);
  const double *xs = x.data(), *ys = y.data(), *ds = d.data(), *soft = smoothing.data();
  const i64 *power = powers.data(), *member = members.data(), *from = start.data(), *at = order.data();
  auto *rows = static_cast<double*>(vectors.mutable_data()), *made = static_cast<double*>(coefficients.mutable_data());
  const py::gil_scoped_release free;
  std::atomic<bool> failed{false};
  std::atomic<i64> next{0};
  parallel(std::min<i64>(groups, std::max<i64>(1, std::min<i64>(api().threads(), groups * n * n * n >> 16))), [&](i64) {
    std::vector<double> near(static_cast<std::size_t>(p * dims)), far(near.size()), left(static_cast<std::size_t>(n * n)), work(static_cast<std::size_t>(n)), shift(static_cast<std::size_t>(dims)), scale(shift.size()), here(shift.size());
    std::vector<int> pivots(static_cast<std::size_t>(n));
    for (i64 g; !failed && (g = next++) < groups;) {
      const i64* mine = member + g * p;
      double *right = made + g * sides * n, *a = left.data();
      for (i64 k = 0; k < dims; ++k) {
        double low = ys[mine[0] * dims + k], high = low;
        for (i64 i = 1; i < p; ++i) low = std::min(low, ys[mine[i] * dims + k]), high = std::max(high, ys[mine[i] * dims + k]);
        shift[static_cast<std::size_t>(k)] = (high + low) / 2;
        const double half = (high - low) / 2;
        scale[static_cast<std::size_t>(k)] = half == 0.0 ? 1.0 : half;
      }
      for (i64 i = 0; i < p; ++i)
        for (i64 k = 0; k < dims; ++k) near[static_cast<std::size_t>(i * dims + k)] = ys[mine[i] * dims + k] * epsilon;
      for (i64 i = 0; i < p; ++i)
        for (i64 j = 0; j <= i; ++j) a[i * n + j] = a[j * n + i] = kernel(which, apart(near.data() + i * dims, near.data() + j * dims, dims));
      for (i64 i = 0; i < p; ++i) {
        for (i64 k = 0; k < dims; ++k) here[static_cast<std::size_t>(k)] = (ys[mine[i] * dims + k] - shift[static_cast<std::size_t>(k)]) / scale[static_cast<std::size_t>(k)];
        for (i64 j = 0; j < r; ++j) a[i * n + p + j] = a[(p + j) * n + i] = monomial(here.data(), power + j * dims, dims);
        a[i * n + i] += soft[mine[i]];
      }
      for (i64 i = p; i < n; ++i) std::fill_n(a + i * n + p, r, 0.0);
      for (i64 s = 0; s < sides; ++s) {
        for (i64 i = 0; i < p; ++i) right[s * n + i] = ds[mine[i] * sides + s];
        std::fill_n(right + s * n + p, r, 0.0);
      }
      char upper = 'U';
      int size = static_cast<int>(n), many = static_cast<int>(sides), info = 0;
      solve(&upper, &size, &many, a, &size, pivots.data(), right, &size, work.data(), &size, &info);
      if (info) {
        failed = true;
        return;
      }
      for (i64 t = from[g]; t < from[g + 1]; ++t) {
        const double* place = xs + at[t] * dims;
        double* row = rows + t * n;
        for (i64 k = 0; k < dims; ++k) here[static_cast<std::size_t>(k)] = place[k] * epsilon;
        for (i64 i = 0; i < p; ++i) row[i] = kernel(which, apart(here.data(), near.data() + i * dims, dims));
        for (i64 k = 0; k < dims; ++k) here[static_cast<std::size_t>(k)] = (place[k] - shift[static_cast<std::size_t>(k)]) / scale[static_cast<std::size_t>(k)];
        for (i64 j = 0; j < r; ++j) row[p + j] = monomial(here.data(), power + j * dims, dims);
      }
    }
  });
  return !failed;
}

}  // namespace

void add_rbf(py::module_& m) {
  m.def("rbf_systems", &systems, py::arg("x"), py::arg("y"), py::arg("d"), py::arg("smoothing"), py::arg("kernel"), py::arg("epsilon"), py::arg("powers"), py::arg("members"), py::arg("start"), py::arg("order"),
        py::arg("dsysv"), py::arg("vectors").noconvert(), py::arg("coefficients").noconvert());
}

}  // namespace turbosci
