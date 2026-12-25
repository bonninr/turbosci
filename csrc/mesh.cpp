// Points in the simplices of a Delaunay triangulation. scipy walks from the
// simplex of one point to that of the next; where a walk ends may depend on
// where it began, for points on an edge. So each thread walks through its part
// from a guess, and then the start of every part is walked again from where the
// part before it ended, until the walk is on a simplex it was on before.
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "lines.h"

namespace turbosci {
using i32 = std::int32_t;

namespace {

using std::size_t;
using Numbers = py::array_t<double, py::array::c_style>;
using Ints = py::array_t<int, py::array::c_style>;
constexpr i64 kMostAxes = 8;

template <int kAxes>
struct Mesh {
  i64 any_axes, count;  // of axes and simplices
  const double *equations, *transform, *low, *high;
  const int* neighbours;
  double scale, shift, eps, eps_broad;

  TURBO_INLINE i64 axes() const { return kAxes ? kAxes : any_axes; }

  TURBO_INLINE double part(const double* t, const double* x, i64 i) const {
    const i64 d = axes();
    double sum = 0;
    for (i64 j = 0; j < d; ++j) sum += t[d * i + j] * (x[j] - t[d * d + j]);
    return sum;
  }
  // Coordinates of x in a simplex; false once one is out of bounds.
  bool inside(const double* t, const double* x, double* c) const {
    const i64 d = axes();
    c[d] = 1.0;
    for (i64 i = 0; i < d; ++i) {
      c[i] = part(t, x, i);
      c[d] -= c[i];
      if (!(-eps <= c[i] && c[i] <= 1 + eps)) return false;
    }
    return -eps <= c[d] && c[d] <= 1 + eps;
  }
  TURBO_INLINE bool outside(const double* x) const {
    for (i64 i = 0; i < axes(); ++i)
      if (x[i] < low[i] - eps || x[i] > high[i] + eps) return true;
    return false;
  }
  TURBO_INLINE double above(i64 simplex, const double* z) const {
    const i64 d = axes();
    const double* e = equations + simplex * (d + 2);
    double sum = e[d + 1];
    for (i64 k = 0; k <= d; ++k) sum += e[k] * z[k];
    return sum;
  }

  int look_at_all(const double* x, double* c) const {
    const i64 d = axes(), size = d * (d + 1);
    if (outside(x)) return -1;
    for (i64 s = 0; s < count; ++s) {
      const double* t = transform + s * size;
      if (t[0] == t[0]) {
        if (inside(t, x, c)) return static_cast<int>(s);
        continue;
      }
      // A flat simplex: its neighbours, with a wide edge towards it.
      for (i64 k = 0; k <= d; ++k) {
        const int n = neighbours[(d + 1) * s + k];
        if (n == -1) continue;
        t = transform + n * size;
        if (t[0] != t[0]) continue;
        c[d] = 1.0;
        for (i64 i = 0; i < d; ++i) c[i] = part(t, x, i), c[d] -= c[i];
        bool in = true;
        for (i64 m = 0; m <= d && in; ++m) in = -(neighbours[(d + 1) * n + m] == s ? eps_broad : eps) <= c[m] && c[m] <= 1 + eps;
        if (in) return n;
      }
    }
    return -1;
  }

  TURBO_INLINE int directed(const double* x, double* c, int& start) const {
    const i64 d = axes();
    int s = start;
    if (s < 0 || s >= count) s = 0;
    i64 cycle = 0;
    const i64 most = 1 + count / 4;
    for (; cycle < most; ++cycle) {
      if (s == -1) break;
      const double* t = transform + s * d * (d + 1);
      int in = 1;
      for (i64 k = 0; k <= d; ++k) {
        if (k == d) {
          c[d] = 1.0;
          for (i64 j = 0; j < d; ++j) c[d] -= c[j];
        } else {
          c[k] = part(t, x, k);
        }
        if (c[k] < -eps) {
          const int m = neighbours[(d + 1) * s + k];
          if (m == -1) {
            start = s;
            return -1;
          }
          s = m, in = -1;
          break;
        }
        if (!(c[k] <= 1 + eps)) in = 0;
      }
      if (in == -1) continue;
      if (in == 0) s = look_at_all(x, c);
      break;
    }
    if (cycle == most) s = look_at_all(x, c);
    start = s;
    return s;
  }

  // The simplex of x, or -1. `start` is where the walk begins, then where it
  // ended.
  TURBO_INLINE int find(const double* x, double* c, int& start) const {
    if (outside(x) || count <= 0) return -1;
    const i64 d = axes();
    int s = start;
    if (s < 0 || s >= count) s = 0;
    double z[kMostAxes + 1];
    z[d] = 0;
    for (i64 i = 0; i < d; ++i) z[i] = x[i], z[d] += x[i] * x[i];
    z[d] *= scale;
    z[d] += shift;
    double best = above(s, z);
    for (bool changed = true; changed;) {
      if (best > 0) break;
      changed = false;
      for (i64 k = 0; k <= d; ++k) {
        const int n = neighbours[(d + 1) * s + k];
        if (n == -1) continue;
        const double away = above(n, z);
        if (away > best + eps * (1 + std::fabs(best))) s = n, best = away, changed = true;
      }
    }
    start = s;
    return directed(x, c, start);
  }
};

// take(i, simplex, coordinates) for every point; may come twice for a point.
template <int kAxes, class Take>
void walk(const Mesh<kAxes>& mesh, const double* x, i64 n, const Take& take) {
  const i64 d = mesh.axes(), count = std::min<i64>(parts(n, n * 64), n / 64 + 1);
  std::vector<int> after(static_cast<size_t>(n));
  const auto run = [&](i64 t) TURBO_LAMBDA {
    double c[kMostAxes + 1];
    int start = 0;
    for (i64 i = n * t / count; i < n * (t + 1) / count; ++i) {
      const int s = mesh.find(x + i * d, c, start);
      after[static_cast<size_t>(i)] = start;
      take(i, s, c);
    }
  };
  parallel(count, run);
  for (i64 t = 1; t < count; ++t) {
    const i64 lo = n * t / count;
    double c[kMostAxes + 1];
    int start = after[static_cast<size_t>(lo - 1)], guess = 0;
    for (i64 i = lo; i < n; ++i) {
      if (start == guess) break;  // from here on both walks are the same
      const int s = mesh.find(x + i * d, c, start);
      take(i, s, c);
      guess = after[static_cast<size_t>(i)];
      after[static_cast<size_t>(i)] = start;
    }
  }
}

struct Given {
  Numbers equations, transform, low, high;
  Ints neighbours;
};

template <class F>
bool with_mesh(const Given& g, double scale, double shift, double eps, double eps_broad, i64 axes, F&& f) {
  const i64 count = g.neighbours.ndim() == 2 ? g.neighbours.shape(0) : -1;
  if (axes < 1 || axes > kMostAxes || count < 1 || g.neighbours.shape(1) != axes + 1 || g.equations.size() != count * (axes + 2) || g.transform.size() != count * axes * (axes + 1) || g.low.size() != axes || g.high.size() != axes) return false;
  const auto run = [&](auto kind) {
    const Mesh<decltype(kind)::value> mesh{axes, count, g.equations.data(), g.transform.data(), g.low.data(), g.high.data(), g.neighbours.data(), scale, shift, eps, eps_broad};
    const py::gil_scoped_release free;
    for (i64 k = 0; k < count * (axes + 1); ++k)
      if (mesh.neighbours[k] < -1 || mesh.neighbours[k] >= count) return false;
    f(mesh);
    return true;
  };
  return axes == 2 ? run(std::integral_constant<int, 2>{}) : axes == 3 ? run(std::integral_constant<int, 3>{}) : run(std::integral_constant<int, 0>{});
}

bool find_simplices(const Numbers& equations, const Numbers& transform, const Ints& neighbours, const Numbers& low, const Numbers& high, double scale, double shift, double eps, double eps_broad, const Numbers& x, Ints& out) {
  if (x.ndim() != 2 || out.size() != x.shape(0)) return false;
  const double* from = x.data();
  int* to = out.mutable_data();
  const i64 n = x.shape(0);
  return with_mesh({equations, transform, low, high, neighbours}, scale, shift, eps, eps_broad, x.shape(1), [&](const auto& mesh) { walk(mesh, from, n, [&](i64 i, int s, const double*) TURBO_LAMBDA { to[i] = s; }); });
}

// Linear interpolation in the simplices, for `columns` values at each point.
bool on_mesh(const Numbers& equations, const Numbers& transform, const Ints& neighbours, const Numbers& low, const Numbers& high, double scale, double shift, double eps, double eps_broad, const Numbers& x, const Ints& simplices, const Numbers& values, double fill, Numbers& out) {
  if (x.ndim() != 2 || out.ndim() != 2 || values.ndim() != 2 || simplices.ndim() != 2 || out.shape(0) != x.shape(0) || out.shape(1) != values.shape(1) || simplices.shape(0) != neighbours.shape(0) || simplices.shape(1) != x.shape(1) + 1) return false;
  const i64 n = x.shape(0), d = x.shape(1), columns = values.shape(1);
  const double *from = x.data(), *value = values.data();
  const int* corner = simplices.data();
  double* to = out.mutable_data();
  for (i64 k = 0; k < simplices.size(); ++k)
    if (corner[k] < 0 || corner[k] >= values.shape(0)) return false;
  return with_mesh({equations, transform, low, high, neighbours}, scale, shift, eps, eps_broad, d, [&](const auto& mesh) {
    walk(mesh, from, n, [&](i64 i, int s, const double* c) TURBO_LAMBDA {
      double* row = to + i * columns;
      if (s == -1) {
        std::fill(row, row + columns, fill);
        return;
      }
      const int* corners = corner + s * (d + 1);
      for (i64 k = 0; k < columns; ++k) {
        double sum = 0;
        for (i64 j = 0; j <= d; ++j) sum = sum + c[j] * value[corners[j] * columns + k];
        row[k] = sum;
      }
    });
  });
}

}  // namespace

// The transforms from places to barycentric coordinates of each simplex, as
// scipy has them from LAPACK (dgetrf and dgetrs of OpenBLAS): elimination by
// columns, then both triangles for each unit vector. How BLAS adds up products
// and takes them away depends on the processor: kSum for the elimination and
// kTake for the first triangle say whether at once or one by one, and with one
// rounding or two. left[i] is true
// where the matrix is nearly singular: those are left undone.
template <int D, int kSum, int kTake>
TURBO_INLINE bool transform_of(const double* points, const i32* corner, double* out) {
  double a[D][D], x[D][D] = {}, norm = 0;  // a[column][row]
  const double* last = points + static_cast<i64>(corner[D]) * D;
  for (int j = 0; j < D; ++j)  // scipy's T[i, j], whose rows are LAPACK's columns
    for (int i = 0; i < D; ++i) a[i][j] = points[static_cast<i64>(corner[j]) * D + i] - last[i];
  for (int j = 0; j < D; ++j) {
    double sum = 0;
    for (int i = 0; i < D; ++i) sum += std::fabs(a[j][i]);
    norm = std::max(norm, sum);
  }
  int pivot[D];
  for (int j = 0; j < D; ++j) {
    double* b = a[j];
    for (int i = 0; i < j; ++i) std::swap(b[i], b[pivot[i]]);
    for (int i = 1; i < D; ++i) {
      if constexpr (kSum < 2) {
        double sum = 0;
        for (int k = 0; k < std::min(i, j); ++k) sum = kSum ? std::fma(a[k][i], b[k], sum) : sum + a[k][i] * b[k];
        b[i] -= sum;
      } else {
        for (int k = 0; k < std::min(i, j); ++k) b[i] = kSum == 3 ? std::fma(-a[k][i], b[k], b[i]) : b[i] - a[k][i] * b[k];
      }
    }
    int best = j;
    for (int i = j + 1; i < D; ++i)
      if (std::fabs(b[i]) > std::fabs(b[best])) best = i;
    pivot[j] = best;
    if (!(std::fabs(b[best]) > 1e-150)) return false;
    if (best != j)
      for (int k = 0; k <= j; ++k) std::swap(a[k][j], a[k][best]);
    const double by = 1.0 / b[j];
    for (int i = j + 1; i < D; ++i) b[i] *= by;
  }
  const auto take = [](double from, double p, double q) { return kTake == 1 ? std::fma(-p, q, from) : from - p * q; };
  double most = 0;
  for (int c = 0; c < D; ++c) {
    double* b = x[c];
    b[c] = 1;
    for (int i = 0; i < D; ++i) std::swap(b[i], b[pivot[i]]);
    if constexpr (kTake < 2) {
      for (int i = 0; i < D; ++i)
        for (int k = i + 1; k < D; ++k) b[k] = take(b[k], b[i], a[i][k]);
    } else {
      for (int i = 1; i < D; ++i) {
        double sum = 0;
        for (int k = 0; k < i; ++k) sum = kTake == 3 ? std::fma(a[k][i], b[k], sum) : sum + a[k][i] * b[k];
        b[i] -= sum;
      }
    }
    for (int i = D - 1; i >= 0; --i) {
      b[i] *= 1.0 / a[i][i];
      for (int k = 0; k < i; ++k) b[k] = take(b[k], b[i], a[i][k]);
    }
    double sum = 0;
    for (int i = 0; i < D; ++i) sum += std::fabs(b[i]);
    most = std::max(most, sum);
    std::copy_n(b, D, out + c * D);
  }
  std::copy_n(last, D, out + D * D);
  return norm * most < 1e10;
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && defined(__gnu_linux__)
#define TURBO_FUSED __attribute__((target_clones("fma", "default")))
#else
#define TURBO_FUSED
#endif
template <int D, int kSum, int kTake>
TURBO_FUSED void transforms_of(const double* points, const i32* corners, double* out, bool* left, i64 lo, i64 hi) {
  for (i64 s = lo; s < hi; ++s) left[s] = !transform_of<D, kSum, kTake>(points, corners + s * (D + 1), out + s * (D + 1) * D);
}

bool transforms(const py::array_t<double, py::array::c_style>& points, const py::array_t<i32, py::array::c_style>& corners, int way, py::array_t<double, py::array::c_style>& out, py::array_t<bool, py::array::c_style>& left) {
  if (points.ndim() != 2 || corners.ndim() != 2 || corners.shape(1) != points.shape(1) + 1) return false;
  const i64 d = points.shape(1), n = corners.shape(0);
  if ((d != 2 && d != 3) || out.size() != n * (d + 1) * d || left.size() != n) return false;
  const double* p = points.data();
  const i32* c = corners.data();
  double* to = out.mutable_data();
  bool* undone = left.mutable_data();
  const py::gil_scoped_release free;
  using Run = void(const double*, const i32*, double*, bool*, i64, i64);
  const auto pick = [&]<int... kWay>(std::integer_sequence<int, kWay...>) {
    static constexpr Run* kRuns[2][16] = {{&transforms_of<2, kWay % 4, kWay / 4>...}, {&transforms_of<3, kWay % 4, kWay / 4>...}};
    return kRuns[d - 2][way & 15];
  };
  Run* run = pick(std::make_integer_sequence<int, 16>{});
  ranges(n, parts(n, n * 32), [&](i64 lo, i64 hi) { run(p, c, to, undone, lo, hi); });
  return true;
}

void add_mesh(py::module_& m) {
  m.def("mesh_transforms", &transforms, py::arg("points"), py::arg("corners"), py::arg("way"), py::arg("out").noconvert(), py::arg("left").noconvert());
  m.def("find_simplices", &find_simplices, py::arg("equations"), py::arg("transform"), py::arg("neighbours"), py::arg("low"), py::arg("high"), py::arg("scale"), py::arg("shift"), py::arg("eps"), py::arg("eps_broad"), py::arg("x"), py::arg("out").noconvert());
  m.def("on_mesh", &on_mesh, py::arg("equations"), py::arg("transform"), py::arg("neighbours"), py::arg("low"), py::arg("high"), py::arg("scale"), py::arg("shift"), py::arg("eps"), py::arg("eps_broad"), py::arg("x"), py::arg("simplices"), py::arg("values"), py::arg("fill"), py::arg("out").noconvert());
}

}  // namespace turbosci
