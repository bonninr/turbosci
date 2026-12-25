// Loops that scipy runs while it holds the interpreter lock, or one pair at a
// time. They do scipy's arithmetic in scipy's order, so the last bits are the
// same; `trusted` in _common.py compares both before the first use.
#include "arrays.h"
#include "clones.h"
#include "fourier.h"
#include "image.h"
#include "image_loops.h"
#include "lines.h"
#include "near.h"
#include "pool.h"
#include "special.h"
#include "steps.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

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
  const double* b;       // m rows, turned: against all of them or those after the row itself
  const double* norm_a;  // cosine only
  const double* norm_b;
  i64 lo, hi, m, width;
  double* out;
  bool above;  // only pairs above the diagonal, one after the other as in pdist
  bool past;   // results go past the caches
};

// Eight rows of b side by side, so that one step of the sum is one vector.
std::unique_ptr<double[]> turned(const double* b, i64 m, i64 n) {
  const i64 groups = (m + kLanes - 1) / kLanes;
  auto made = turbosci::room<double>(groups * kLanes * n);
  turbosci::ranges(groups, turbosci::parts(groups, m * n), [&](i64 lo, i64 hi) {
    for (i64 g = lo; g < hi; ++g)
      for (i64 l = 0; l < kLanes; ++l) {
        const i64 j = g * kLanes + l;
        for (i64 k = 0; k < n; ++k) made[(g * n + k) * kLanes + l] = j < m ? b[j * n + k] : 0.0;
      }
  });
  return made;
}

template <Metric metric>
TURBO_INLINE void pairs(const Pairs& p) {
  const i64 n = p.width;
  const i64 tile = std::max<i64>(i64{1} << 14, kLanes * n) / (kLanes * n) * kLanes;  // rows; 128 KiB
  const auto held = turbosci::room<double>(p.past ? tile : 1);
  for (i64 t0 = p.above ? (p.lo + 1) / kLanes * kLanes : 0; t0 < p.m; t0 += tile) {
    const i64 t1 = std::min(t0 + tile, p.m);
    for (i64 i = p.lo; i < p.hi; ++i) {
      const double* x = p.a + i * n;
      const i64 from = p.above ? std::max(t0, i + 1) : t0;
      if (from >= t1) break;
      double* place = p.out + (p.above ? i * (2 * p.m - i - 1) / 2 + from - i - 1 : i * p.m + from);
      double* row = p.past ? held.get() : place;  // starts with the distance to row `from`
      for (i64 j = t0 + (from - t0) / kLanes * kLanes; j < t1; j += kLanes) {
        const double* y = p.b + j * n;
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
          sum.store(row + (j - from));
        } else {
          double found[kLanes];
          sum.store(found);
          for (i64 l = first; l < last; ++l) row[l - from] = found[l - j];
        }
      }
      const i64 count = t1 - from;
      if constexpr (metric == Metric::euclidean)
        for (i64 j = 0; j < count; ++j) row[j] = std::sqrt(row[j]);
      if constexpr (metric == Metric::cosine) {
        const double norm = p.norm_a[i], *norm_b = p.norm_b + from;
        for (i64 j = 0; j < count; ++j) {
          double c = row[j] / (norm * norm_b[j]);
          c = c > 1.0 ? 1.0 : c;
          c = c < -1.0 ? -1.0 : c;
          row[j] = 1.0 - c;
        }
      }
      if (p.past) turbosci::put_past(row, count, place);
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

// cdist(a, b), or pdist(a) if b is None.
void distances(const std::string& metric, const Array& a, const py::object& other, Array& out) {
  const bool above = other.is_none();
  const Array b = above ? a : other.cast<Array>();
  need(a.ndim() == 2 && b.ndim() == 2 && a.shape(1) == b.shape(1) && a.shape(1) > 0);
  const i64 rows = a.shape(0), m = b.shape(0), n = a.shape(1), size = above ? rows * (rows - 1) / 2 : rows * m;
  need(out.size() == size);
  const bool cosines = metric == "cosine";
  void (*loop)(const Pairs&) = metric == "euclidean" ? euclidean : metric == "sqeuclidean" ? sqeuclidean : metric == "cityblock" ? cityblock : cosine;
  need(cosines || metric == "euclidean" || metric == "sqeuclidean" || metric == "cityblock");
  if (!size) return;
  Pairs p{a.data(), nullptr, nullptr, nullptr, 0, 0, m, n, out.mutable_data(), above, turbosci::goes_past(size * 8)};
  const double* given = b.data();
  py::gil_scoped_release nogil;
  const auto side_by_side = turned(given, m, n);
  p.b = side_by_side.get();
  std::vector<double> norm_a, norm_b;
  if (cosines) {
    norm_a = norms(p.a, rows, n);
    norm_b = above ? norm_a : norms(given, m, n);
    p.norm_a = norm_a.data();
    p.norm_b = norm_b.data();
  }
  // Rows of about as many pairs for every part.
  const i64 count = turbosci::parts(rows, size * n);
  std::vector<i64> cuts{0};
  for (i64 i = 0, done = 0; i < rows; ++i) {
    done += above ? rows - i - 1 : m;
    if (done >= size / count * static_cast<i64>(cuts.size()) && static_cast<i64>(cuts.size()) < count) cuts.push_back(i + 1);
  }
  cuts.push_back(rows);
  turbosci::parallel(static_cast<i64>(cuts.size()) - 1, [&](i64 t) {
    Pairs part = p;
    part.lo = cuts[static_cast<std::size_t>(t)];
    part.hi = cuts[static_cast<std::size_t>(t) + 1];
    loop(part);
  });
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

// Places lo ... hi - 1; D axes, or any number if 0.
template <i64 D>
bool linear_rows(const std::vector<Axis>& axes, const double* v, const double* x, bool strict, bool filled, double outside, double* found,
                 i64 lo, i64 hi, const std::atomic<bool>& left) {
  const i64 d = D ? D : static_cast<i64>(axes.size());
  x += lo * d;
  for (; lo < hi; ++lo, x += d) {
    if (lo % 1024 == 0 && left) return true;  // another part found something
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

bool linear_part(const std::vector<Axis>& axes, const double* v, const double* x, bool strict, bool filled, double outside, double* found,
                 i64 lo, i64 hi, const std::atomic<bool>& left) {
  const auto rows = axes.size() == 3 ? linear_rows<3> : axes.size() == 4 ? linear_rows<4> : linear_rows<0>;
  return rows(axes, v, x, strict, filled, outside, found, lo, hi, left);
}

// Values at places. Outside of the grid: `fill`, or a straight
// line further on if None. Returns false where scipy has something to report:
// a place outside with `strict`, or a warning.
bool linear(const Array& values, const std::vector<Array>& grid, const Array& places, bool strict, const py::object& fill,
            Array& out) {
  const i64 d = static_cast<i64>(grid.size());
  need(d > 0 && d <= kMostAxes && values.ndim() == d && places.ndim() == 2 && places.shape(1) == d);
  need(out.size() == places.shape(0));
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
  const double *v = values.data(), *first = places.data();
  double* found = out.mutable_data();
  const i64 size = out.size();
  py::gil_scoped_release nogil;
  std::atomic<bool> left{false};
  turbosci::ranges(size, turbosci::parts(size, size * (i64{4} << d)), [&](i64 lo, i64 hi) {
    if (!linear_part(axes, v, first, strict, filled, outside, found, lo, hi, left)) left = true;
  });
  return !left;
}

// numpy's straight lines between the points of interp1d, `low` and `high` on
// either side of them. Left to the caller (false): a place outside with
// `strict`, and points that are not in order.
struct Line {
  const double *at, *value;
  i64 size;
  std::vector<double> slope;
  std::vector<std::int32_t> start;  // for each cell the last point of the cells before it
  double low, factor, top;
  int steps = 0;  // points of the fullest cell

  Line(const double* at_, const double* value_, i64 size_) : at(at_), value(value_), size(size_) {}

  bool set() {
    if (size > i64{1} << 24) return false;
    slope.resize(static_cast<std::size_t>(size));
    for (i64 j = 0; j + 1 < size; ++j) slope[static_cast<std::size_t>(j)] = (value[j + 1] - value[j]) / (at[j + 1] - at[j]);
    const i64 cells = std::clamp<i64>(4 * size, 256, i64{1} << 16);
    low = at[0];
    factor = static_cast<double>(cells) / (at[size - 1] - low);
    top = static_cast<double>(cells - 1);
    if (!std::isfinite(factor) || !std::isfinite(at[size - 1] - low) || !(factor > 0)) return false;
    std::vector<std::int32_t> many(static_cast<std::size_t>(cells) + 1);
    for (i64 j = 0; j < size; ++j) ++many[static_cast<std::size_t>(cell(at[j])) + 1];
    start.resize(static_cast<std::size_t>(cells));
    std::int32_t before = 0;
    for (i64 c = 0; c < cells; ++c) {
      before += many[static_cast<std::size_t>(c)];
      start[static_cast<std::size_t>(c)] = std::max(before - 1, 0);
      steps = std::max(steps, many[static_cast<std::size_t>(c) + 1]);
    }
    return true;
  }
  // Neither a rounded difference nor a rounded product changes the order of two numbers.
  std::int32_t cell(double x) const {
    const double c = (x - low) * factor;
    return static_cast<std::int32_t>(c < top ? c : top);
  }
};

// The lines at a batch of places, whose last points at or before them are known.
template <class Slope>
TURBO_INLINE void on_lines(const double* at, const double* value, const Slope& slope, const std::int32_t* place, const double* x, i64 count, double* out) {
  for (i64 k = 0; k < count; ++k) {
    const std::int32_t j = place[k];
    out[k] = slope(j) * (x[k] - at[j]) + value[j];
  }
  for (i64 k = 0; k < count; ++k) {
    const std::int32_t j = place[k];
    if (at[j] == x[k]) {
      out[k] = value[j];
    } else if (out[k] != out[k]) {
      if (x[k] != x[k]) {
        out[k] = x[k];
        continue;
      }
      out[k] = slope(j) * (x[k] - at[j + 1]) + value[j + 1];
      if (out[k] != out[k] && value[j] == value[j + 1]) out[k] = value[j];
    }
  }
}

constexpr i64 kBatch = 64;

TURBO_INLINE bool some_odd(const double* x, i64 count, double first, double end) {
  int odd = 0;  // outside or NaN
  for (i64 k = 0; k < count; ++k) odd |= !(x[k] >= first) | !(x[k] <= end);
  return odd;
}

TURBO_CLONES bool straight_part(const Line& line, const double* x, i64 n, bool strict, double low, double high, double* out) {
  const double *at = line.at, *slope = line.slope.data(), end = at[line.size - 1];
  const std::int32_t *start = line.start.data(), last = static_cast<std::int32_t>(line.size) - 1;
  std::int32_t place[kBatch];
  for (i64 i = 0; i < n; i += kBatch, x += kBatch, out += kBatch) {
    const i64 count = std::min(kBatch, n - i);
    const bool odd = some_odd(x, count, line.low, end);
    if (!odd) {
      for (i64 k = 0; k < count; ++k) place[k] = start[line.cell(x[k])];
    } else {
      for (i64 k = 0; k < count; ++k) {
        const bool in = x[k] >= line.low && x[k] <= end;
        if (strict && !in && x[k] == x[k]) return false;
        place[k] = in ? start[line.cell(x[k])] : 0;
      }
    }
    if (line.steps <= 4) {
      for (int s = 0; s < line.steps; ++s)
        for (i64 k = 0; k < count; ++k) place[k] += place[k] < last && at[place[k] + 1] <= x[k];
    } else {
      for (i64 k = 0; k < count; ++k)
        if (x[k] >= at[place[k]]) place[k] = static_cast<std::int32_t>(std::upper_bound(at + place[k], at + std::min(place[k] + line.steps, last) + 1, x[k]) - at) - 1;
    }
    on_lines(at, line.value, [slope](std::int32_t j) TURBO_LAMBDA { return slope[j]; }, place, x, count, out);
    if (odd)
      for (i64 k = 0; k < count; ++k) out[k] = x[k] < line.low ? low : x[k] > end ? high : out[k];
  }
  return true;
}

// The same without a table, from each place on to the next: for places in
// order, and for fewer places than points.
TURBO_CLONES bool walk_part(const double* at, const double* value, i64 size, const double* x, i64 n, bool strict, double low, double high, double* out) {
  const double first = at[0], end = at[size - 1];
  const std::int32_t last = static_cast<std::int32_t>(size) - 1;
  std::int32_t place[kBatch], j = 0;
  for (i64 i = 0; i < n; i += kBatch, x += kBatch, out += kBatch) {
    const i64 count = std::min(kBatch, n - i);
    const bool odd = some_odd(x, count, first, end);
    for (i64 k = 0; k < count; ++k) {
      const double v = x[k];
      if (odd && !(v >= first && v <= end)) {
        if (strict && v == v) return false;
        place[k] = 0;
        continue;
      }
      if (at[j] <= v) {
        for (int steps = 0; j < last && at[j + 1] <= v; ++j)
          if (++steps > 8) {
            j = static_cast<std::int32_t>(std::upper_bound(at + j, at + size, v) - at) - 1;
            break;
          }
      } else {
        j = static_cast<std::int32_t>(std::upper_bound(at, at + j, v) - at) - 1;
      }
      place[k] = j;
    }
    // Past the last point there is no line; what is at it gets its value.
    on_lines(at, value, [=](std::int32_t p) TURBO_LAMBDA {
      const std::int32_t q = p < last ? p : last - 1;
      return (value[q + 1] - value[q]) / (at[q + 1] - at[q]);
    }, place, x, count, out);
    if (odd)
      for (i64 k = 0; k < count; ++k) out[k] = x[k] < first ? low : x[k] > end ? high : out[k];
  }
  return true;
}

TURBO_CLONES bool ascends(const double* x, i64 n) {  // n steps
  int down = 0;
  for (i64 i = 0; i < n; ++i) down |= !(x[i] <= x[i + 1]);
  return !down;
}
bool in_order(const double* x, i64 n) {
  std::atomic<bool> good{true};
  if (n > 1)
    turbosci::ranges(n - 1, turbosci::parts(n - 1, n / 4), [&](i64 lo, i64 hi) {
      for (i64 i = lo; good && i < hi; i += 4096)
        if (!ascends(x + i, std::min<i64>(4096, hi - i))) good = false;
    });
  return good;
}

bool straight(const Array& at, const Array& value, const Array& x, bool strict, double low, double high, Array& out) {
  if (at.ndim() != 1 || value.ndim() != 1 || at.size() != value.size() || x.size() != out.size() || !x.size()) return false;
  if (at.size() < 2 || at.size() >= std::numeric_limits<std::int32_t>::max()) return false;
  Line line(at.data(), value.data(), at.size());
  const double* from = x.data();
  double* to = out.mutable_data();
  const i64 n = x.size();
  py::gil_scoped_release nogil;
  if (!in_order(line.at, line.size)) return false;
  const bool walk = line.size > n || in_order(from, n) || !line.set();
  std::atomic<bool> left{false};
  turbosci::ranges(n, turbosci::parts(n, n * 4), [&](i64 lo, i64 hi) {
    if (!(walk ? walk_part(line.at, line.value, line.size, from + lo, hi - lo, strict, low, high, to + lo)
               : straight_part(line, from + lo, hi - lo, strict, low, high, to + lo)))
      left = true;
  });
  return !left;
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
  turbosci::add_filters(m);
  turbosci::add_fourier(m);
  turbosci::add_moments(m);
  turbosci::add_regions(m);
  turbosci::add_resample(m);
  turbosci::add_tree(m);
  turbosci::add_ode(m);
  turbosci::add_fit(m);
  turbosci::add_smirnov(m);
  turbosci::add_smooth(m);
  turbosci::add_sparse(m);
  turbosci::add_graph(m);
  turbosci::add_mesh(m);
  turbosci::add_pairs(m);
  turbosci::add_studentized(m);
  turbosci::add_assign(m);
  turbosci::add_rbf(m);
  turbosci::add_exponents(m);
  turbosci::add_lines(m);
  turbosci::add_steps(m);
  turbosci::add_near(m);
  turbosci::add_special(m);
  m.def("distances", &distances, py::arg("metric"), py::arg("a"), py::arg("b"), py::arg("out").noconvert());
  m.def("linear", &linear, py::arg("values"), py::arg("grid"), py::arg("places"), py::arg("strict"), py::arg("fill"),
        py::arg("out").noconvert());
  m.def("straight", &straight, py::arg("at"), py::arg("value"), py::arg("x"), py::arg("strict"), py::arg("low"), py::arg("high"), py::arg("out").noconvert());
}
