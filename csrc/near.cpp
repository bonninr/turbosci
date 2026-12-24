// Nearest neighbours and neighbours within a distance, for points in the plane
// and in space. The points are sorted into the cells of a grid, so that those
// of a cell lie next to each other in memory. The queries are taken cell by
// cell as well: what one of them reads is in the cache for the next.
//
// The distances have the bits of scipy's KDTree. Where a rounding could decide
// which points it returns, or in what order, the query is left to it.
#include "near.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "pool.h"

namespace turbosci {
namespace {

using Array = py::array_t<double, py::array::c_style>;
using i32 = std::int32_t;
using u64 = std::uint64_t;

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kSlack = 1e-6;   // of a cell, for the rounding of places in cells
constexpr double kDoubt = 1e-12;  // of the largest square of a distance in play
constexpr i64 kMostNear = 32;     // neighbours of a query
constexpr i64 kMostRings = 6;     // of cells around the one of a query
constexpr i64 kMostPoints = i64{1} << 27;
constexpr i64 kStep = 4;          // squares worked out together

// The cell in the high half, the number of the row in the low one.
inline i64 cell_in(u64 item) { return static_cast<i64>(item >> 32); }
inline i64 row_in(u64 item) { return static_cast<i64>(item & 0xffffffffu); }

template <int D>
class Grid {
 public:
  // At least `width` wide cells with about `each` points. Returns false if
  // the points are not spread well enough for a grid to pay off.
  bool set(const double* x, i64 n, double width, double each) {
    if (!box(x, n)) return false;
    double volume = 1;
    for (int k = 0; k < D; ++k) {
      const double extent = high_[k] - low_[k];
      if (!(extent > 0) || !(extent < 1e100) || extent < 1e-100) return false;
      volume *= extent;
    }
    width = std::max(width, std::pow(volume * each / static_cast<double>(n), 1.0 / D));
    if (!(width > 0)) return false;
    cells_ = 1;
    for (int k = 0; k < D; ++k) {
      const double across = std::floor((high_[k] - low_[k]) / width);
      if (across > 1e6) return false;
      size_[k] = std::max<i64>(1, static_cast<i64>(across));
      per_[k] = static_cast<double>(size_[k]) / (high_[k] - low_[k]);
      cells_ *= size_[k];
      if (cells_ > 8 * n + 64) return false;
    }
    start_ = room<i32>(cells_ + 1);
    index_ = room<i32>(n + kStep);
    for (auto& a : at_) a = room<double>(n + kStep);
    start_[cells_] = static_cast<i32>(n);
    std::atomic<i64> crowd{0};  // points that share the cell of a point, in all
    sorted(x, n, [&](i64 lo, i64 hi, const u64* items, i64 count, i64 first) {
      std::vector<i32> next(static_cast<std::size_t>(hi - lo));
      for (i64 j = 0; j < count; ++j) ++next[static_cast<std::size_t>(cell_in(items[j]) - lo)];
      i64 shared = 0;
      for (i64 c = lo, at = first; c < hi; ++c) {
        const i64 here = std::exchange(next[static_cast<std::size_t>(c - lo)], static_cast<i32>(at));
        start_[c] = static_cast<i32>(at);
        at += here;
        shared += here * here;
      }
      crowd += shared;
      for (i64 j = 0; j < count; ++j) {
        const i64 i = row_in(items[j]);
        const i32 to = next[static_cast<std::size_t>(cell_in(items[j]) - lo)]++;
        index_[to] = static_cast<i32>(i);
        for (int k = 0; k < D; ++k) at_[k][to] = x[i * D + k];
      }
    });
    std::fill_n(index_.get() + n, kStep, 0);
    for (auto& a : at_) std::fill_n(a.get() + n, kStep, 0.0);
    return static_cast<double>(crowd) <= 32 * (1 + static_cast<double>(n) / static_cast<double>(cells_)) * static_cast<double>(n);
  }

  // The rows of x in the order of their cells.
  std::unique_ptr<u64[]> by_cell(const double* x, i64 n) const {
    auto made = room<u64>(n);
    sorted(x, n, [&](i64 lo, i64 hi, const u64* items, i64 count, i64 first) {
      std::vector<i32> next(static_cast<std::size_t>(hi - lo));
      for (i64 j = 0; j < count; ++j) ++next[static_cast<std::size_t>(cell_in(items[j]) - lo)];
      i32 at = static_cast<i32>(first);
      for (auto& c : next) {
        const i32 here = std::exchange(c, at);
        at += here;
      }
      for (i64 j = 0; j < count; ++j) made[next[static_cast<std::size_t>(cell_in(items[j]) - lo)]++] = items[j];
    });
    return made;
  }

  // In cells from the first one on; outside of the grid below 0 or above size.
  double place(double x, int k) const { return (x - low_[k]) * per_[k]; }
  i64 clamp(double cells, int k) const {
    return cells > 0 ? cells < static_cast<double>(size_[k] - 1) ? static_cast<i64>(cells) : size_[k] - 1 : 0;
  }
  i64 cell_of(const double* x) const {
    i64 c = 0;
    for (int k = 0; k < D; ++k) c = c * size_[k] + clamp(place(x[k], k), k);
    return c;
  }
  i64 size(int k) const { return size_[k]; }
  double per(int k) const { return per_[k]; }

  // f(first, end) for the points in the cells from ... to of the last axis,
  // where `line` is the cell of the axes before it.
  template <class F>
  TURBO_INLINE void run(i64 line, i64 from, i64 to, F&& f) const {
    const i64 c = line * size_[D - 1];
    f(static_cast<i64>(start_[c + from]), static_cast<i64>(start_[c + to + 1]));
  }
  const double* at(int k) const { return at_[k].get(); }
  const i32* index() const { return index_.get(); }

  // A bound for the squares of the distances that a tree adds up for x.
  double largest(const double* x) const {
    double sum = 0;
    for (int k = 0; k < D; ++k) {
      const double side = std::max(high_[k], x[k]) - std::min(low_[k], x[k]);
      sum += side * side;
    }
    return sum;
  }

 private:
  bool box(const double* x, i64 n) {
    const i64 count = parts(n, n * 4);
    std::vector<double> found(static_cast<std::size_t>(count * 2 * D));
    parallel(count, [&](i64 t) {
      const i64 lo = n * t / count, hi = n * (t + 1) / count;
      double low[D], high[D];
      for (int k = 0; k < D; ++k) low[k] = high[k] = x[lo * D + k];
      for (i64 i = lo; i < hi; ++i)
        for (int k = 0; k < D; ++k) {
          low[k] = std::min(low[k], x[i * D + k]);
          high[k] = std::max(high[k], x[i * D + k]);
        }
      std::copy_n(low, D, found.begin() + 2 * t * D);
      std::copy_n(high, D, found.begin() + (2 * t + 1) * D);
    });
    for (int k = 0; k < D; ++k) {
      low_[k] = high_[k] = x[k];
      for (i64 t = 0; t < count; ++t) {
        low_[k] = std::min(low_[k], found[static_cast<std::size_t>(2 * t * D + k)]);
        high_[k] = std::max(high_[k], found[static_cast<std::size_t>((2 * t + 1) * D + k)]);
      }
      if (!std::isfinite(low_[k]) || !std::isfinite(high_[k])) return false;
    }
    return true;
  }

  // f(first cell, end, items, count, how many come before them) on all cores,
  // for ranges of cells and the rows of x in them.
  template <class F>
  void sorted(const double* x, i64 n, F&& f) const {
    constexpr i64 kBuckets = 256;
    int shift = 0;
    while ((cells_ - 1) >> shift >= kBuckets) ++shift;
    const i64 buckets = ((cells_ - 1) >> shift) + 1, tasks = parts(n, n * 8);
    const auto cell = room<i32>(n);
    const auto items = room<u64>(n);
    std::vector<i32> many(static_cast<std::size_t>(tasks * kBuckets));
    parallel(tasks, [&](i64 t) {
      i32 mine[kBuckets] = {};
      for (i64 i = n * t / tasks; i < n * (t + 1) / tasks; ++i) {
        const i64 c = cell_of(x + i * D);
        cell[i] = static_cast<i32>(c);
        ++mine[c >> shift];
      }
      std::copy_n(mine, kBuckets, many.begin() + t * kBuckets);
    });
    std::vector<i64> first(static_cast<std::size_t>(buckets) + 1);
    i32 at = 0;
    for (i64 b = 0; b < buckets; ++b) {
      first[static_cast<std::size_t>(b)] = at;
      for (i64 t = 0; t < tasks; ++t) {
        const i32 here = std::exchange(many[static_cast<std::size_t>(t * kBuckets + b)], at);
        at += here;
      }
    }
    first[static_cast<std::size_t>(buckets)] = n;
    parallel(tasks, [&](i64 t) {
      i32 next[kBuckets];
      std::copy_n(many.begin() + t * kBuckets, kBuckets, next);
      for (i64 i = n * t / tasks; i < n * (t + 1) / tasks; ++i) items[next[cell[i] >> shift]++] = static_cast<u64>(cell[i]) << 32 | static_cast<u64>(i);
    });
    ranges(buckets, parts(buckets, n * 16), [&](i64 lo, i64 hi) {
      for (i64 b = lo; b < hi; ++b) {
        const i64 from = first[static_cast<std::size_t>(b)];
        f(b << shift, std::min((b + 1) << shift, cells_), items.get() + from, first[static_cast<std::size_t>(b) + 1] - from, from);
      }
    });
  }

  double low_[D], high_[D], per_[D];
  i64 size_[D], cells_ = 0;
  std::unique_ptr<i32[]> start_, index_;
  std::unique_ptr<double[]> at_[D];
};

// Squares of the distances from x to the points first ... first + count - 1,
// added up in scipy's order, and the numbers of these points. Writes up to
// kStep - 1 more of both.
template <int D>
TURBO_INLINE void squares(const Grid<D>& grid, const double* x, i64 first, i64 count, double* out, i32* index) {
#if defined(__GNUC__)
  typedef double Four __attribute__((vector_size(32)));
  for (i64 i = 0; i < count; i += kStep) {
    Four sum{};
    for (int k = 0; k < D; ++k) {
      Four p;
      __builtin_memcpy(&p, grid.at(k) + first + i, 32);
      p = p - x[k];
      sum = k ? sum + p * p : p * p;
    }
    __builtin_memcpy(out + i, &sum, 32);
    __builtin_memcpy(index + i, grid.index() + first + i, 16);
  }
#else
  for (i64 i = 0; i < count; ++i) {
    double sum = 0;
    for (int k = 0; k < D; ++k) sum += (grid.at(k)[first + i] - x[k]) * (grid.at(k)[first + i] - x[k]);
    out[i] = sum;
    index[i] = grid.index()[first + i];
  }
#endif
}

// What a query looks at, one run of points behind the other.
struct Seen {
  std::vector<double> square;
  std::vector<i32> index;
  i64 count = 0;

  template <int D>
  TURBO_INLINE void add(const Grid<D>& grid, const double* x, i64 first, i64 end) {
    if (static_cast<i64>(square.size()) < count + end - first + kStep) grow(count + end - first + kStep);
    squares<D>(grid, x, first, end - first, square.data() + count, index.data() + count);
    count += end - first;
  }

 private:
  void grow(i64 n) {
    square.resize(static_cast<std::size_t>(2 * n));
    index.resize(static_cast<std::size_t>(2 * n));
  }
};

// ---- The nearest ones ------------------------------------------------------

// The `most` nearest points so far, in order.
struct Best {
  double square[kMostNear + 1];
  i32 index[kMostNear + 1];
  i64 most;

  void clear() { std::fill_n(square, most, kInfinity); }
  void add(double s, i32 i) {
    i64 at = most - 1;
    for (; at > 0 && square[at - 1] > s; --at) {
      square[at] = square[at - 1];
      index[at] = index[at - 1];
    }
    square[at] = s;
    index[at] = i;
  }
};

// Whether the neighbours of x are beyond doubt.
template <int D>
TURBO_INLINE bool nearest_of(const Grid<D>& grid, const double* x, Best& best, Seen& seen) {
  double place[D];
  i64 cell[D];
  for (int k = 0; k < D; ++k) {
    place[k] = grid.place(x[k], k);
    if (!(place[k] > -1 && place[k] < static_cast<double>(grid.size(k)) + 1)) return false;  // far outside
    cell[k] = grid.clamp(place[k], k);
  }
  best.clear();
  for (i64 ring = 1; ring <= kMostRings; ++ring) {
    i64 from[D], to[D];
    double free = kInfinity;  // no point beyond the cells looked at is nearer
    for (int k = 0; k < D; ++k) {
      from[k] = std::max<i64>(cell[k] - ring, 0);
      to[k] = std::min(cell[k] + ring, grid.size(k) - 1);
      if (from[k] > 0) free = std::min(free, (place[k] - static_cast<double>(from[k]) - kSlack) / grid.per(k));
      if (to[k] < grid.size(k) - 1) free = std::min(free, (static_cast<double>(to[k] + 1) - place[k] - kSlack) / grid.per(k));
    }
    seen.count = 0;
    const auto look = [&](i64 first, i64 end) TURBO_LAMBDA { seen.add(grid, x, first, end); };
    for (i64 a = from[0]; a <= to[0]; ++a)
      for (i64 b = D == 3 ? from[1] : 0; b <= (D == 3 ? to[1] : 0); ++b) {
        const i64 line = D == 3 ? a * grid.size(1) + b : a;
        const bool new_line = ring == 1 || std::abs(a - cell[0]) == ring || (D == 3 && std::abs(b - cell[1]) == ring);
        if (new_line) {
          grid.run(line, from[D - 1], to[D - 1], look);
        } else {  // only its two ends are new
          if (cell[D - 1] - ring >= 0) grid.run(line, cell[D - 1] - ring, cell[D - 1] - ring, look);
          if (cell[D - 1] + ring < grid.size(D - 1)) grid.run(line, cell[D - 1] + ring, cell[D - 1] + ring, look);
        }
      }
    double worst = best.square[best.most - 1];
    const double* square = seen.square.data();
    for (i64 i = 0; i < seen.count; ++i)
      if (square[i] < worst) {
        best.add(square[i], seen.index[static_cast<std::size_t>(i)]);
        worst = best.square[best.most - 1];
      }
    if (free > 0 && worst < free * free) {
      bool sure = worst - best.square[best.most - 2] > kDoubt * grid.largest(x);
      for (i64 i = 0; i + 1 < best.most; ++i) sure = sure && best.square[i] < best.square[i + 1];
      return sure;
    }
    if (free == kInfinity) return false;  // all points seen: too few of them
  }
  return false;
}

template <int D>
struct Nearest {
  const Grid<D>& grid;
  const double* x;
  const u64* order;  // of the queries
  i64 k;
  double* distance;
  i64* index;
};

template <int D>
TURBO_INLINE void nearest_part(const Nearest<D>& q, i64 lo, i64 hi, Seen& seen, std::vector<i64>& left) {
  Best best;
  best.most = q.k + 1;
  for (i64 at = lo; at < hi; ++at) {
    const i64 i = row_in(q.order[at]);
    if (!nearest_of<D>(q.grid, q.x + i * D, best, seen)) {
      left.push_back(i);
      continue;
    }
    for (i64 j = 0; j < q.k; ++j) {
      q.distance[i * q.k + j] = std::sqrt(best.square[j]);
      q.index[i * q.k + j] = best.index[j];
    }
  }
}
TURBO_CLONES void nearest_plane(const Nearest<2>& q, i64 lo, i64 hi, Seen& seen, std::vector<i64>& left) { nearest_part<2>(q, lo, hi, seen, left); }
TURBO_CLONES void nearest_space(const Nearest<3>& q, i64 lo, i64 hi, Seen& seen, std::vector<i64>& left) { nearest_part<3>(q, lo, hi, seen, left); }

py::array_t<i64> as_array(const std::vector<std::vector<i64>>& found) {
  std::vector<i64> all;
  for (const auto& part : found) all.insert(all.end(), part.begin(), part.end());
  return py::array_t<i64>(static_cast<py::ssize_t>(all.size()), all.data());
}

bool usable(const Array& points, const Array& x) {
  return points.ndim() == 2 && x.ndim() == 2 && points.shape(1) == x.shape(1) && (x.shape(1) == 2 || x.shape(1) == 3) &&
         points.shape(0) <= kMostPoints && x.shape(0) > 0 && x.shape(0) <= kMostPoints;
}

// The k nearest points of every row of x: fills distance and index, but for the
// rows whose numbers it returns. None if this is not for a grid.
template <int D>
py::object nearest_in(const Array& points, const Array& x, i64 k, Array& distance, py::array_t<i64, py::array::c_style>& index) {
  const i64 n = points.shape(0), m = x.shape(0);
  const double *p = points.data(), *from = x.data();
  double* to = distance.mutable_data();
  i64* to_index = index.mutable_data();
  std::vector<std::vector<i64>> left;
  std::atomic<i64> many{0};
  bool done = false;
  {
    py::gil_scoped_release nogil;
    Grid<D> grid;
    if (grid.set(p, n, 0.0, std::max(1.0, 0.4 * static_cast<double>(k + 1)))) {
      const auto order = grid.by_cell(from, m);
      const Nearest<D> query{grid, from, order.get(), k, to, to_index};
      const i64 count = parts(m, m * 64 * k);
      left.resize(static_cast<std::size_t>(count));
      parallel(count, [&](i64 t) {
        auto& mine = left[static_cast<std::size_t>(t)];
        Seen seen;
        for (i64 lo = m * t / count, end = m * (t + 1) / count; lo < end && many <= m / 16; lo += 256) {
          const auto before = mine.size();
          if constexpr (D == 2) nearest_plane(query, lo, std::min(lo + 256, end), seen, mine);
          else nearest_space(query, lo, std::min(lo + 256, end), seen, mine);
          many += static_cast<i64>(mine.size() - before);
        }
      });
      done = many <= m / 16;
    }
  }
  if (!done) return py::none();
  return as_array(left);
}

py::object nearest(const Array& points, const Array& x, i64 k, Array& distance, py::array_t<i64, py::array::c_style>& index) {
  if (!usable(points, x) || k < 1 || k > kMostNear || k >= points.shape(0) || distance.size() != x.shape(0) * k || index.size() != distance.size())
    return py::none();
  return x.shape(1) == 2 ? nearest_in<2>(points, x, k, distance, index) : nearest_in<3>(points, x, k, distance, index);
}

// ---- Those within a distance -----------------------------------------------

template <int D>
struct Ball {
  const Grid<D>& grid;
  const double* x;
  const u64* order;  // of the queries
  const double* radius;
  i64* many;  // neighbours of each row, -1 for those left
};

void sort_few(i32* x, i64 n) {
  if (n > 40) return std::sort(x, x + n);
  for (i64 a = 1; a < n; ++a) {
    const i32 v = x[a];
    i64 b = a;
    for (; b > 0 && x[b - 1] > v; --b) x[b] = x[b - 1];
    x[b] = v;
  }
}

// Puts the neighbours of row i behind those found so far. Returns how many, or
// -1 if there is a doubt.
template <int D>
TURBO_INLINE i64 within(const Ball<D>& q, i64 i, Seen& seen, std::vector<i32>& found) {
  const Grid<D>& grid = q.grid;
  const double *x = q.x + i * D, r = q.radius[i], square = r * r, doubt = kDoubt * std::max(square, grid.largest(x));
  const double least = square - doubt, most = square + doubt;
  if (!std::isfinite(most)) return -1;
  i64 from[D], to[D];
  for (int k = 0; k < D; ++k) {
    const double place = grid.place(x[k], k), reach = r * grid.per(k) + kSlack;
    from[k] = grid.clamp(place - reach, k);
    to[k] = grid.clamp(place + reach, k);
  }
  seen.count = 0;
  const auto look = [&](i64 first, i64 end) TURBO_LAMBDA { seen.add(grid, x, first, end); };
  for (i64 a = from[0]; a <= to[0]; ++a)
    for (i64 b = D == 3 ? from[1] : 0; b <= (D == 3 ? to[1] : 0); ++b)
      grid.run(D == 3 ? a * grid.size(1) + b : a, from[D - 1], to[D - 1], look);
  const std::size_t before = found.size();
  found.resize(before + static_cast<std::size_t>(seen.count));
  i32* const mine = found.data() + before;
  const double* s = seen.square.data();
  const i32* index = seen.index.data();
  int doubtful = 0;
  i64 many = 0;
  for (i64 j = 0; j < seen.count; ++j) {
    mine[many] = index[j];
    many += s[j] <= square;
    doubtful |= (s[j] >= least) & (s[j] <= most);
  }
  found.resize(before + static_cast<std::size_t>(doubtful ? 0 : many));
  return doubtful ? -1 : many;
}

template <int D>
TURBO_INLINE void within_part(const Ball<D>& q, i64 lo, i64 hi, bool keep, Seen& seen, std::vector<i32>& found, std::vector<i64>& left) {
  for (i64 at = lo; at < hi; ++at) {
    const i64 i = row_in(q.order[at]), many = within<D>(q, i, seen, found);
    q.many[i] = many;
    if (many < 0) left.push_back(i);
    else if (keep) sort_few(found.data() + found.size() - many, many);
    if (!keep) found.clear();
  }
}
TURBO_CLONES void within_plane(const Ball<2>& q, i64 lo, i64 hi, bool keep, Seen& seen, std::vector<i32>& found, std::vector<i64>& left) {
  within_part<2>(q, lo, hi, keep, seen, found, left);
}
TURBO_CLONES void within_space(const Ball<3>& q, i64 lo, i64 hi, bool keep, Seen& seen, std::vector<i32>& found, std::vector<i64>& left) {
  within_part<3>(q, lo, hi, keep, seen, found, left);
}

// Lists of the numbers found, one for every row. Each number is one object,
// however often it comes up.
class Lists {
 public:
  explicit Lists(i64 n) : numbers_(static_cast<std::size_t>(n)) { collecting_ = PyGC_Disable(); }
  ~Lists() {
    for (PyObject* number : numbers_) Py_XDECREF(number);
    if (collecting_) PyGC_Enable();
  }
  PyObject* make(const i32* items, i64 count) {
    PyObject* made = PyList_New(static_cast<Py_ssize_t>(count));
    if (!made) throw py::error_already_set();
    for (i64 j = 0; j < count; ++j) {
      PyObject*& number = numbers_[static_cast<std::size_t>(items[j])];
      if (!number && !(number = PyLong_FromLong(items[j]))) {
        Py_DECREF(made);
        throw py::error_already_set();
      }
      Py_INCREF(number);
      PyList_SET_ITEM(made, static_cast<Py_ssize_t>(j), number);
    }
    return made;
  }

 private:
  std::vector<PyObject*> numbers_;
  int collecting_;  // nothing here can be garbage, so the collector may pause
};

template <int D>
py::object within_in(const Array& points, const Array& x, const Array& radius, py::array& out) {
  const i64 n = points.shape(0), m = x.shape(0);
  const double *p = points.data(), *from = x.data(), *r = radius.data();
  const bool lists = out.dtype().kind() == 'O';
  double widest = 0;
  for (i64 i = 0; i < m; ++i) {
    if (!(r[i] >= 0) || !std::isfinite(r[i])) return py::none();
    widest = std::max(widest, r[i]);
  }
  const i64 count = parts(m, m * 128);
  std::vector<std::vector<i64>> left(static_cast<std::size_t>(count));
  std::vector<std::vector<i32>> found(static_cast<std::size_t>(count));
  const auto held = room<i64>(lists ? m : 1);
  i64* const many = lists ? held.get() : static_cast<i64*>(out.mutable_data());
  std::unique_ptr<u64[]> order;
  std::atomic<i64> doubts{0};
  bool done = false;
  {
    py::gil_scoped_release nogil;
    Grid<D> grid;
    if (grid.set(p, n, widest, 2.0)) {
      order = grid.by_cell(from, m);
      const Ball<D> query{grid, from, order.get(), r, many};
      parallel(count, [&](i64 t) {
        auto& mine = left[static_cast<std::size_t>(t)];
        std::vector<i32> numbers;  // not next to those of other threads
        Seen seen;
        for (i64 lo = m * t / count, end = m * (t + 1) / count; lo < end && doubts <= m / 16; lo += 256) {
          const auto before = mine.size();
          if constexpr (D == 2) within_plane(query, lo, std::min(lo + 256, end), lists, seen, numbers, mine);
          else within_space(query, lo, std::min(lo + 256, end), lists, seen, numbers, mine);
          doubts += static_cast<i64>(mine.size() - before);
        }
        found[static_cast<std::size_t>(t)] = std::move(numbers);
      });
      done = doubts <= m / 16;
    }
  }
  if (!done) return py::none();
  if (lists) {
    // Cell by cell here too: neighbours of neighbours are mostly the same.
    auto** to = static_cast<PyObject**>(out.mutable_data());
    Lists made(n);
    for (i64 t = 0; t < count; ++t) {
      const i32* items = found[static_cast<std::size_t>(t)].data();
      for (i64 at = m * t / count; at < m * (t + 1) / count; ++at) {
        const i64 i = row_in(order[at]);
        if (many[i] < 0) continue;
        PyObject* old = std::exchange(to[i], made.make(items, many[i]));
        items += many[i];
        Py_XDECREF(old);
      }
    }
  }
  return as_array(left);
}

// The points within radius[i] of row i of x, as lists in an array of objects or
// as numbers of points. Returns the rows left over, or None as above.
py::object within_radius(const Array& points, const Array& x, const Array& radius, py::array& out) {
  if (!usable(points, x) || radius.size() != x.shape(0) || out.size() != x.shape(0) || !(out.flags() & py::array::c_style) || !out.writeable()) return py::none();
  if (out.dtype().kind() != 'O' && !(out.dtype().kind() == 'i' && out.itemsize() == 8)) return py::none();
  return x.shape(1) == 2 ? within_in<2>(points, x, radius, out) : within_in<3>(points, x, radius, out);
}

}  // namespace

void add_near(py::module_& m) {
  m.def("near_nearest", &nearest, py::arg("points"), py::arg("x"), py::arg("k"), py::arg("distance").noconvert(), py::arg("index").noconvert());
  m.def("near_within", &within_radius, py::arg("points"), py::arg("x"), py::arg("radius"), py::arg("out").noconvert());
}

}  // namespace turbosci
