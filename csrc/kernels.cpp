// Loops that scipy runs while it holds the interpreter lock, or one pair at a
// time. They do scipy's arithmetic in scipy's order, so the last bits are the
// same; `trusted` in _common.py compares both before the first use. Threads
// are the caller's business: each of them calls with a range of its own.
#include "image.h"
#include "image_loops.h"
#include "pool.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && defined(__gnu_linux__)
#define TURBO_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define TURBO_CLONES
#endif
#if defined(__GNUC__)
#define TURBO_INLINE inline __attribute__((always_inline))
#define TURBO_LAMBDA __attribute__((always_inline))
#else
#define TURBO_INLINE __forceinline
#define TURBO_LAMBDA
#endif

namespace py = pybind11;

namespace {

using i64 = std::int64_t;
using Array = py::array_t<double, py::array::c_style>;

void need(bool ok) {
  if (!ok) throw std::invalid_argument("turbosci: unexpected shape");
}

// ---- Distances of pairs of rows -------------------------------------------

constexpr i64 kLanes = 8;

// Eight numbers in vector registers. Compilers keep a plain array in memory.
#if defined(__GNUC__)
struct Lanes {
  typedef double Half __attribute__((vector_size(32)));
  typedef i64 Bits __attribute__((vector_size(32)));
  Half low, high;

  static TURBO_INLINE Lanes load(const double* p) {
    Lanes x;
    std::memcpy(&x.low, p, 32);
    std::memcpy(&x.high, p + 4, 32);
    return x;
  }
  static TURBO_INLINE Lanes gather(const double* const* p, i64 k) {
    return {Half{p[0][k], p[1][k], p[2][k], p[3][k]}, Half{p[4][k], p[5][k], p[6][k], p[7][k]}};
  }
  TURBO_INLINE void scatter(double* const* p, i64 k) const {
    for (int l = 0; l < 4; ++l) p[l][k] = low[l];
    for (int l = 0; l < 4; ++l) p[l + 4][k] = high[l];
  }
  static TURBO_INLINE Lanes all(double v) { return {Half{v, v, v, v}, Half{v, v, v, v}}; }
  TURBO_INLINE void store(double* p) const {
    std::memcpy(p, &low, 32);
    std::memcpy(p + 4, &high, 32);
  }
  TURBO_INLINE Lanes operator+(const Lanes& o) const { return {low + o.low, high + o.high}; }
  TURBO_INLINE Lanes operator-(const Lanes& o) const { return {low - o.low, high - o.high}; }
  TURBO_INLINE Lanes operator*(const Lanes& o) const { return {low * o.low, high * o.high}; }
  TURBO_INLINE Lanes abs() const {
    constexpr i64 rest = std::numeric_limits<i64>::max();
    const Bits mask{rest, rest, rest, rest};
    return {(Half)((Bits)low & mask), (Half)((Bits)high & mask)};
  }
};
#else
struct Lanes {
  double v[kLanes];

  static Lanes load(const double* p) {
    Lanes x;
    std::copy(p, p + kLanes, x.v);
    return x;
  }
  static Lanes all(double value) {
    Lanes x;
    std::fill(x.v, x.v + kLanes, value);
    return x;
  }
  void store(double* p) const { std::copy(v, v + kLanes, p); }
  template <class F>
  static TURBO_INLINE Lanes each(F&& f) {
    Lanes x;
    for (i64 l = 0; l < kLanes; ++l) x.v[l] = f(l);
    return x;
  }
  static Lanes gather(const double* const* p, i64 k) {
    return each([&](i64 l) { return p[l][k]; });
  }
  void scatter(double* const* p, i64 k) const {
    for (i64 l = 0; l < kLanes; ++l) p[l][k] = v[l];
  }
  Lanes operator+(const Lanes& o) const { return each([&](i64 l) { return v[l] + o.v[l]; }); }
  Lanes operator-(const Lanes& o) const { return each([&](i64 l) { return v[l] - o.v[l]; }); }
  Lanes operator*(const Lanes& o) const { return each([&](i64 l) { return v[l] * o.v[l]; }); }
  Lanes abs() const { return each([&](i64 l) { return std::fabs(v[l]); }); }
};
#endif

enum class Metric { euclidean, sqeuclidean, cityblock, cosine };

struct Pairs {
  const double* a;       // rows lo ... hi - 1 are done
  const double* b;       // m rows, against all of them or those after the row itself
  const double* norm_a;  // cosine only
  const double* norm_b;
  i64 lo, hi, m, width;
  double* out;
  bool above;  // only pairs above the diagonal, one after the other as in pdist
};

// Eight rows of b at a time, turned so that one step of the sum is one vector.
template <Metric metric>
TURBO_INLINE void pairs(const Pairs& p) {
  const i64 n = p.width;
  const i64 tile = std::max<i64>(i64{1} << 14, kLanes * n) / (kLanes * n) * kLanes;  // rows; 128 KiB
  std::vector<double> turned(static_cast<std::size_t>(tile * n));
  for (i64 t0 = p.above ? (p.lo + 1) / kLanes * kLanes : 0; t0 < p.m; t0 += tile) {
    const i64 t1 = std::min(t0 + tile, p.m);
    for (i64 j = t0; j < t1; ++j)
      for (i64 k = 0; k < n; ++k)
        turned[static_cast<std::size_t>((j - t0) / kLanes * kLanes * n + k * kLanes + (j - t0) % kLanes)] = p.b[j * n + k];
    for (i64 i = p.lo; i < p.hi; ++i) {
      const double* x = p.a + i * n;
      const i64 from = p.above ? std::max(t0, i + 1) : t0;
      if (from >= t1) break;
      double* row = p.above ? p.out + i * (2 * p.m - i - 1) / 2 - i - 1 : p.out + i * p.m;
      for (i64 j = t0 + (from - t0) / kLanes * kLanes; j < t1; j += kLanes) {
        const double* y = turned.data() + (j - t0) * n;
        Lanes sum = Lanes::all(0.0);
        if constexpr (metric == Metric::cosine) {
          // scipy adds up the even and the odd columns apart.
          Lanes odd = sum;
          i64 k = 0;
          for (; k + 1 < n; k += 2, y += 2 * kLanes) {
            sum = sum + Lanes::all(x[k]) * Lanes::load(y);
            odd = odd + Lanes::all(x[k + 1]) * Lanes::load(y + kLanes);
          }
          sum = sum + odd;
          if (k < n) sum = sum + Lanes::all(x[k]) * Lanes::load(y);
        } else {
          for (i64 k = 0; k < n; ++k, y += kLanes) {
            const Lanes d = Lanes::all(x[k]) - Lanes::load(y);
            sum = sum + (metric == Metric::cityblock ? d.abs() : d * d);
          }
        }
        const i64 first = std::max(from, j), last = std::min(j + kLanes, t1);
        if (last - first == kLanes) {
          sum.store(row + j);
        } else {
          double found[kLanes];
          sum.store(found);
          for (i64 l = first; l < last; ++l) row[l] = found[l - j];
        }
      }
      if constexpr (metric == Metric::euclidean)
        for (i64 j = from; j < t1; ++j) row[j] = std::sqrt(row[j]);
      if constexpr (metric == Metric::cosine) {
        const double norm = p.norm_a[i], *norm_b = p.norm_b;
        for (i64 j = from; j < t1; ++j) {
          double c = row[j] / (norm * norm_b[j]);
          c = c > 1.0 ? 1.0 : c;
          c = c < -1.0 ? -1.0 : c;
          row[j] = 1.0 - c;
        }
      }
    }
  }
}

TURBO_CLONES void euclidean(const Pairs& p) { pairs<Metric::euclidean>(p); }
TURBO_CLONES void sqeuclidean(const Pairs& p) { pairs<Metric::sqeuclidean>(p); }
TURBO_CLONES void cityblock(const Pairs& p) { pairs<Metric::cityblock>(p); }
TURBO_CLONES void cosine(const Pairs& p) { pairs<Metric::cosine>(p); }

std::vector<double> norms(const double* x, i64 rows, i64 width) {
  std::vector<double> found(static_cast<std::size_t>(rows));
  for (i64 i = 0; i < rows; ++i, x += width) {
    double sum = 0, odd = 0;
    i64 k = 0;
    for (; k + 1 < width; k += 2) {
      sum += x[k] * x[k];
      odd += x[k + 1] * x[k + 1];
    }
    sum += odd;
    if (k < width) sum += x[k] * x[k];
    found[static_cast<std::size_t>(i)] = std::sqrt(sum);
  }
  return found;
}

// Rows lo ... hi - 1 of cdist(a, b), or of pdist(a) if b is None.
void distances(const std::string& metric, const Array& a, const py::object& other, Array& out, i64 lo, i64 hi) {
  const bool above = other.is_none();
  const Array b = above ? a : other.cast<Array>();
  need(a.ndim() == 2 && b.ndim() == 2 && a.shape(1) == b.shape(1) && a.shape(1) > 0);
  const i64 rows = a.shape(0), m = b.shape(0);
  need(0 <= lo && lo <= hi && hi <= rows && out.size() == (above ? rows * (rows - 1) / 2 : rows * m));
  Pairs p{a.data(), b.data(), nullptr, nullptr, lo, hi, m, a.shape(1), out.mutable_data(), above};
  py::gil_scoped_release nogil;
  if (metric == "euclidean") return euclidean(p);
  if (metric == "sqeuclidean") return sqeuclidean(p);
  if (metric == "cityblock") return cityblock(p);
  need(metric == "cosine");
  const auto norm_a = norms(p.a, rows, p.width), norm_b = above ? norm_a : norms(p.b, m, p.width);
  p.norm_a = norm_a.data();
  p.norm_b = norm_b.data();
  cosine(p);
}

// ---- Density estimates -----------------------------------------------------

constexpr i64 kPlaces = 512;

// -|x - place|^2 / 2 for places of `d` coordinates, those of a kind together.
TURBO_CLONES void exponents(const double* x, const double* places, i64 d, double* out) {
  std::fill(out, out + kPlaces, 0.0);
  for (i64 k = 0; k < d; ++k, places += kPlaces)
    for (i64 j = 0; j < kPlaces; ++j) {
      const double r = x[k] - places[j];
      out[j] += r * r;
    }
  for (i64 j = 0; j < kPlaces; ++j) out[j] = -out[j] / 2.0;
}

// Sums over the points (n, d) of value * norm * exp(...) at places lo ... hi - 1.
void density(const Array& points, const Array& values, const Array& places, double norm, Array& out, i64 lo, i64 hi) {
  need(points.ndim() == 2 && places.ndim() == 2 && points.shape(1) == places.shape(1));
  const i64 n = points.shape(0), d = points.shape(1);
  need(values.size() == n && out.size() == places.shape(0) && 0 <= lo && lo <= hi && hi <= out.size());
  const double *x = points.data(), *v = values.data(), *at = places.data();
  double* sum = out.mutable_data();
  py::gil_scoped_release nogil;
  std::vector<double> turned(static_cast<std::size_t>(kPlaces * d));
  double part[kPlaces];
  for (; lo < hi; lo += kPlaces) {
    const i64 count = std::min(kPlaces, hi - lo);
    for (i64 j = 0; j < count; ++j)
      for (i64 k = 0; k < d; ++k) turned[static_cast<std::size_t>(k * kPlaces + j)] = at[(lo + j) * d + k];
    std::fill(sum + lo, sum + lo + count, 0.0);
    for (i64 i = 0; i < n; ++i) {
      exponents(x + i * d, turned.data(), d, part);
      for (i64 j = 0; j < count; ++j) sum[lo + j] += v[i] * (std::exp(part[j]) * norm);
    }
  }
}

// ---- Recursive filters -----------------------------------------------------

// f(x) for every step of a line of n numbers, on eight lines at once: what a
// filter waits for is its own last result.
template <class F>
TURBO_INLINE void lines(const double* from, double* to, i64 count, i64 n, F&& filter) {
  for (i64 i = 0; i < count; i += kLanes) {
    const i64 used = std::min(kLanes, count - i);
    const double* in[kLanes];
    double* out[kLanes];
    double rest[kLanes];
    for (i64 l = 0; l < kLanes; ++l) {
      in[l] = from + (i + std::min(l, used - 1)) * n;  // the last line again
      out[l] = to + (i + l) * n;
    }
    filter(i, used, [&](auto&& step) TURBO_LAMBDA {
      for (i64 k = 0; k < n; ++k) {
        const Lanes y = step(Lanes::gather(in, k));
        if (used == kLanes) {
          y.scatter(out, k);
        } else {
          y.store(rest);
          for (i64 l = 0; l < used; ++l) out[l][k] = rest[l];
        }
      }
    });
  }
}

constexpr i64 kMostTerms = 16;

// b and a have `terms` numbers each, divided by the first of a.
TURBO_CLONES void recursive(const double* b, const double* a, i64 terms, const double* x, double* out, i64 count, i64 n) {
  lines(x, out, count, n, [&](i64, i64, auto&& run) TURBO_LAMBDA {
    Lanes z[kMostTerms], up[kMostTerms], down[kMostTerms];
    for (i64 k = 0; k < terms; ++k) {
      z[k] = Lanes::all(0.0);
      up[k] = Lanes::all(b[k]);
      down[k] = Lanes::all(a[k]);
    }
    const i64 last = terms - 1;
    run([&](const Lanes& v) TURBO_LAMBDA {
      const Lanes y = z[0] + up[0] * v;
      for (i64 k = 1; k < last; ++k) z[k - 1] = z[k] + v * up[k] - y * down[k];
      z[last - 1] = v * up[last] - y * down[last];
      return y;
    });
  });
}

// Second-order sections of six numbers, in place; two numbers of state for
// each line and section.
TURBO_CLONES void sections(const double* sos, i64 parts, double* x, double* state, i64 count, i64 n) {
  for (i64 s = 0; s < parts; ++s) {
    const double* c = sos + 6 * s;
    lines(x, x, count, n, [&](i64 i, i64 used, auto&& run) TURBO_LAMBDA {
      double first[kLanes] = {}, second[kLanes] = {};
      for (i64 l = 0; l < used; ++l) {
        first[l] = state[((i + l) * parts + s) * 2];
        second[l] = state[((i + l) * parts + s) * 2 + 1];
      }
      Lanes z0 = Lanes::load(first), z1 = Lanes::load(second);
      const Lanes b0 = Lanes::all(c[0]), b1 = Lanes::all(c[1]), b2 = Lanes::all(c[2]), a1 = Lanes::all(c[4]), a2 = Lanes::all(c[5]);
      run([&](const Lanes& v) TURBO_LAMBDA {
        const Lanes y = b0 * v + z0;
        z0 = b1 * v - a1 * y + z1;
        z1 = b2 * v - a2 * y;
        return y;
      });
      z0.store(first);
      z1.store(second);
      for (i64 l = 0; l < used; ++l) {
        state[((i + l) * parts + s) * 2] = first[l];
        state[((i + l) * parts + s) * 2 + 1] = second[l];
      }
    });
  }
}

void lfilter(const Array& b, const Array& a, const Array& x, Array& out) {
  need(x.ndim() == 2 && out.ndim() == 2 && x.shape(0) == out.shape(0) && x.shape(1) == out.shape(1));
  need(b.size() == a.size() && b.size() > 1 && b.size() <= kMostTerms);
  const double *up = b.data(), *down = a.data(), *from = x.data();
  double* to = out.mutable_data();
  const i64 terms = b.size(), count = x.shape(0), n = x.shape(1);
  py::gil_scoped_release nogil;
  recursive(up, down, terms, from, to, count, n);
}

void sosfilt(const Array& sos, Array& x, Array& state) {
  need(sos.ndim() == 2 && sos.shape(1) == 6 && x.ndim() == 2 && state.size() == x.shape(0) * sos.shape(0) * 2);
  const double* c = sos.data();
  double *at = x.mutable_data(), *z = state.mutable_data();
  const i64 parts = sos.shape(0), count = x.shape(0), n = x.shape(1);
  py::gil_scoped_release nogil;
  sections(c, parts, at, z, count, n);
}

// ---- Linear interpolation on a grid ----------------------------------------

struct Axis {
  const double* at;
  i64 size, step;  // step in the values
  bool even;       // a guess is at most a few places off
  double scale;

  Axis(const double* at_, i64 size_, i64 step_) : at(at_), size(size_), step(step_) {
    const double width = (at[size - 1] - at[0]) / static_cast<double>(size - 1);
    scale = 1.0 / width;
    even = std::isfinite(scale);
    for (i64 i = 0; i < size && even; ++i) even = std::fabs(at[i] - at[0] - static_cast<double>(i) * width) <= width;
  }

  // The last place <= x among all but the last.
  i64 find(double x) const {
    if (!even) return std::max<i64>(std::upper_bound(at, at + size - 1, x) - at - 1, 0);
    const double guess = (x - at[0]) * scale;
    i64 i = guess > 0 ? (guess < static_cast<double>(size - 2) ? static_cast<i64>(guess) : size - 2) : 0;
    while (i > 0 && x < at[i]) --i;
    while (i < size - 2 && x >= at[i + 1]) ++i;
    return i;
  }
};

constexpr i64 kMostAxes = 6;

// Whether numpy would warn on the way to a sum that is no finite number: not
// if that comes from a NaN among the values.
bool warns(const double* v, const i64* corner, const double* weight, i64 corners) {
  double sum = 0.0;
  bool poisoned = false;
  for (i64 c = 0; c < corners; ++c) {
    const double value = v[corner[c]], term = value * weight[c];
    if (!std::isfinite(weight[c])) return true;
    if (std::isnan(value)) {
      poisoned = true;
    } else if (!std::isfinite(term) || (!poisoned && !std::isfinite(sum += term))) {
      return true;
    }
  }
  return false;
}

// Values at places lo ... hi - 1. Outside of the grid: `fill`, or a straight
// line further on if None. Returns false where scipy has something to report:
// a place outside with `strict`, or a warning.
bool linear(const Array& values, const std::vector<Array>& grid, const Array& places, bool strict, const py::object& fill,
            Array& out, i64 lo, i64 hi) {
  const i64 d = static_cast<i64>(grid.size());
  need(d > 0 && d <= kMostAxes && values.ndim() == d && places.ndim() == 2 && places.shape(1) == d);
  need(out.size() == places.shape(0) && 0 <= lo && lo <= hi && hi <= out.size());
  std::vector<Axis> axes;
  i64 step = values.size();
  for (i64 k = 0; k < d; ++k) {
    const i64 size = values.shape(k);
    need(size > 1 && grid[static_cast<std::size_t>(k)].size() == size);
    step /= size;
    axes.emplace_back(grid[static_cast<std::size_t>(k)].data(), size, step);
  }
  const bool filled = !fill.is_none();
  const double outside = filled ? fill.cast<double>() : 0.0;
  const double *v = values.data(), *x = places.data() + lo * d;
  double* found = out.mutable_data();
  py::gil_scoped_release nogil;
  for (; lo < hi; ++lo, x += d) {
    double weight[i64{1} << kMostAxes];
    i64 corner[i64{1} << kMostAxes];
    weight[0] = 1.0;
    corner[0] = 0;
    i64 corners = 1;
    bool in = true, nan = false, large = false;
    for (i64 k = 0; k < d; ++k) {
      const Axis& axis = axes[static_cast<std::size_t>(k)];
      in = in && x[k] >= axis.at[0] && x[k] <= axis.at[axis.size - 1];
      nan = nan || std::isnan(x[k]);
      large = large || std::fabs(x[k]) > 1e40;
      const i64 i = axis.find(x[k]);
      const double y = (x[k] - axis.at[i]) / (axis.at[i + 1] - axis.at[i]), rest = 1 - y;
      // The corners in scipy's order: the last axis changes fastest.
      for (i64 c = corners; c-- > 0;) {
        weight[2 * c + 1] = weight[c] * y;
        corner[2 * c + 1] = corner[c] + (i + 1) * axis.step;
        weight[2 * c] = weight[c] * rest;
        corner[2 * c] = corner[c] + i * axis.step;
      }
      corners *= 2;
    }
    if (strict && !in) return false;
    double sum = 0.0;
    for (i64 c = 0; c < corners; ++c) sum += v[corner[c]] * weight[c];
    if (nan ? large : !std::isfinite(sum) && warns(v, corner, weight, corners)) return false;
    found[lo] = nan ? std::numeric_limits<double>::quiet_NaN() : !in && filled ? outside : sum;
  }
  return true;
}

}  // namespace

namespace turbosci {
static const turbo::Api* lent = nullptr;
const turbo::Api& api() { return *lent; }
}  // namespace turbosci

PYBIND11_MODULE(_core, m) {
  const auto capsule = py::module_::import("turbonum._core").attr("api").cast<py::capsule>();
  turbosci::lent = capsule.get_pointer<const turbo::Api>();
  if (turbosci::lent->version < turbo::Api::kVersion) throw py::import_error("turbosci needs a newer turbonum");
  turbosci::add_image(m);
  m.def("distances", &distances, py::arg("metric"), py::arg("a"), py::arg("b"), py::arg("out").noconvert(), py::arg("lo"), py::arg("hi"));
  m.def("density", &density, py::arg("points"), py::arg("values"), py::arg("places"), py::arg("norm"), py::arg("out").noconvert(),
        py::arg("lo"), py::arg("hi"));
  m.def("lfilter", &lfilter, py::arg("b"), py::arg("a"), py::arg("x"), py::arg("out").noconvert());
  m.def("sosfilt", &sosfilt, py::arg("sos"), py::arg("x").noconvert(), py::arg("state").noconvert());
  m.def("linear", &linear, py::arg("values"), py::arg("grid"), py::arg("places"), py::arg("strict"), py::arg("fill"),
        py::arg("out").noconvert(), py::arg("lo"), py::arg("hi"));
}
