// Rows given to columns at the lowest cost: the shortest augmenting paths of
// scipy's linear_sum_assignment (Crouse's algorithm), each step over all the
// columns side by side. Of columns equally near it takes the same one.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "lines.h"

namespace turbosci {
namespace {

constexpr double kFar = std::numeric_limits<double>::infinity();
constexpr i64 kWide = 4;
#if defined(__GNUC__)
typedef double Four __attribute__((vector_size(32)));
typedef i64 Marks __attribute__((vector_size(32)));

template <class V>
TURBO_INLINE V load(const void* p) {
  V v;
  std::memcpy(&v, p, sizeof v);
  return v;
}

// near[j] becomes low + cost[j] - u - v[j] where that is less, and way[j] the
// row; returns the lowest of near. n is a multiple of kWide.
TURBO_CLONES double nearer(const double* cost, const double* v, double low, double u, i64 row, i64 n, double* near, i64* way) {
  const Four a = {low, low, low, low}, b = {u, u, u, u};
  const Marks r = {row, row, row, row};
  Four least = {kFar, kFar, kFar, kFar};
  for (i64 j = 0; j < n; j += kWide) {
    const Four now = load<Four>(near + j), other = a + load<Four>(cost + j) - b - load<Four>(v + j);
    const Marks less = other < now;
    const Four kept = less ? other : now;
    const Marks from = less ? r : load<Marks>(way + j);
    std::memcpy(near + j, &kept, sizeof kept);
    std::memcpy(way + j, &from, sizeof from);
    least = kept < least ? kept : least;
  }
  double low4[4];
  std::memcpy(low4, &least, sizeof least);
  return std::min(std::min(low4[0], low4[1]), std::min(low4[2], low4[3]));
}
TURBO_CLONES i64 equal(const double* near, double low, i64 n, i64* found) {
  i64 count = 0;
  const Four l = {low, low, low, low};
  for (i64 j = 0; j < n; j += kWide) {
    const Marks same = load<Four>(near + j) == l;
    if (same[0] | same[1] | same[2] | same[3])
      for (i64 k = 0; k < kWide; ++k)
        if (same[k]) found[count++] = j + k;
  }
  return count;
}
#else
double nearer(const double* cost, const double* v, double low, double u, i64 row, i64 n, double* near, i64* way) {
  double least = kFar;
  for (i64 j = 0; j < n; ++j) {
    const double other = low + cost[j] - u - v[j];
    if (other < near[j]) near[j] = other, way[j] = row;
    least = std::min(least, near[j]);
  }
  return least;
}
i64 equal(const double* near, double low, i64 n, i64* found) {
  i64 count = 0;
  for (i64 j = 0; j < n; ++j)
    if (near[j] == low) found[count++] = j;
  return count;
}
#endif

// column[i] for each of nr <= nc rows. False if left undone.
bool assign(const py::array& cost, py::array& column) {
  if (cost.ndim() != 2 || !is_type<double>(cost) || !plain(cost) || cost.shape(0) > cost.shape(1)) return false;
  const i64 nr = cost.shape(0), nc = cost.shape(1), wide = (nc + kWide - 1) / kWide * kWide;
  if (column.dtype().kind() != 'i' || column.itemsize() != 8 || !plain(column) || !column.writeable() || column.size() != nr) return false;
  const auto* given = static_cast<const double*>(cost.data());
  auto* to = static_cast<i64*>(column.mutable_data());
  const py::gil_scoped_release free;
  const auto z = [](i64 i) { return static_cast<std::size_t>(i); };
  for (i64 i = 0; i < nr * nc; ++i)
    if (!std::isfinite(given[i])) return false;
  std::vector<double> filled;
  if (wide != nc) {  // columns that are never near
    filled.assign(z(nr * wide), kFar);
    for (i64 i = 0; i < nr; ++i) std::copy_n(given + i * nc, nc, filled.data() + i * wide);
    given = filled.data();
  }
  std::vector<double> u(z(nr), 0.0), v(z(wide), 0.0), open(z(wide)), near(z(wide));
  std::vector<i64> way(z(wide), -1), taken(z(wide), -1), found(z(wide)), order(z(wide)), place(z(wide));
  std::fill_n(to, nr, -1);
  struct Step {
    i64 row, column;
    double apart;
  };
  std::vector<Step> steps;
  for (i64 current = 0; current < nr; ++current) {
    std::copy(v.begin(), v.end(), open.begin());
    std::fill(near.begin(), near.end(), kFar);
    for (i64 k = 0; k < nc; ++k) order[z(k)] = nc - k - 1, place[z(k)] = nc - k - 1;
    steps.clear();
    i64 left = nc, row = current, end = -1;
    double low = 0;
    while (end < 0) {
      low = nearer(given + row * wide, open.data(), low, u[z(row)], row, wide, near.data(), way.data());
      if (!(low < kFar)) return false;
      const i64 count = equal(near.data(), low, wide, found.data());
      // The first in the order of those left, but the last one still free.
      i64 best = found[0];
      for (i64 k = 1; k < count; ++k) {
        const i64 j = found[z(k)];
        const bool free_now = taken[z(j)] < 0, free_best = taken[z(best)] < 0, later = place[z(j)] > place[z(best)];
        if (free_now ? !free_best || later : !free_best && !later) best = j;
      }
      if (taken[z(best)] < 0) end = best;
      steps.push_back({row, best, low});
      if (end < 0) row = taken[z(best)];
      near[z(best)] = kFar, open[z(best)] = -kFar;
      const i64 last = order[z(--left)];
      order[z(place[z(best)])] = last, place[z(last)] = place[z(best)];
    }
    // The distances of the columns gone by, and the rows they had.
    u[z(current)] += low;
    for (const Step& step : steps) {
      if (step.column != end) u[z(taken[z(step.column)])] += low - step.apart;
      v[z(step.column)] -= low - step.apart;
    }
    for (i64 j = end;;) {
      const i64 i = way[z(j)];
      taken[z(j)] = i;
      std::swap(to[i], j);
      if (i == current) break;
    }
  }
  return true;
}

}  // namespace

void add_assign(py::module_& m) { m.def("assign", &assign, py::arg("cost"), py::arg("column").noconvert()); }

}  // namespace turbosci
