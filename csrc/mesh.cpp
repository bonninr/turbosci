// Points in the simplices of a Delaunay triangulation. scipy walks from the
// simplex of one point to that of the next; where a walk ends may depend on
// where it began, for points on an edge. So each thread walks through its part
// from a guess, and then the start of every part is walked again from where the
// part before it ended, until the walk is on a simplex it was on before.
#include <cmath>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "lines.h"

namespace turbosci {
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

void add_mesh(py::module_& m) {
  m.def("find_simplices", &find_simplices, py::arg("equations"), py::arg("transform"), py::arg("neighbours"), py::arg("low"), py::arg("high"), py::arg("scale"), py::arg("shift"), py::arg("eps"), py::arg("eps_broad"), py::arg("x"), py::arg("out").noconvert());
  m.def("on_mesh", &on_mesh, py::arg("equations"), py::arg("transform"), py::arg("neighbours"), py::arg("low"), py::arg("high"), py::arg("scale"), py::arg("shift"), py::arg("eps"), py::arg("eps_broad"), py::arg("x"), py::arg("simplices"), py::arg("values"), py::arg("fill"), py::arg("out").noconvert());
}

}  // namespace turbosci
