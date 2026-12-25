// Trees of clusters from the distances of all pairs, the nearest two joined
// first: the ways of scipy.cluster.hierarchy (Muellner's algorithms), with the
// distances as a full matrix, so that those of one cluster are in a row.
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "held.h"
#include "lines.h"

namespace turbosci {
namespace {

constexpr double kFar = std::numeric_limits<double>::infinity();

// The lowest of row[i] + gone[i], where that is infinite for what is gone.
TURBO_CLONES double lowest(const double* row, const double* gone, i64 n) {
  double low[8];
  std::fill_n(low, 8, kFar);
  i64 i = 0;
  for (; i + 8 <= n; i += 8)
    for (i64 k = 0; k < 8; ++k) {
      const double v = row[i + k] + gone[i + k];
      low[k] = v < low[k] ? v : low[k];
    }
  for (; i < n; ++i) low[0] = std::min(low[0], row[i] + gone[i]);
  return *std::min_element(low, low + 8);
}
// The first of them that is as low as `low`.
TURBO_CLONES i64 place_of(const double* row, const double* gone, i64 n, double low) {
  i64 i = 0;
  for (; i + 32 <= n; i += 32) {
    i64 any = 0;
    for (i64 k = 0; k < 32; ++k) any |= -static_cast<i64>(row[i + k] + gone[i + k] == low);
    if (any) break;
  }
  while (row[i] + gone[i] != low) ++i;
  return i;
}
// The same for the distances so far, which first take in those of a new row.
TURBO_CLONES double nearer(const double* row, const double* gone, i64 n, double* so_far) {
  double low[8];
  std::fill_n(low, 8, kFar);
  i64 i = 0;
  for (; i + 8 <= n; i += 8)
    for (i64 k = 0; k < 8; ++k) {
      so_far[i + k] = so_far[i + k] > row[i + k] ? row[i + k] : so_far[i + k];
      const double v = so_far[i + k] + gone[i + k];
      low[k] = v < low[k] ? v : low[k];
    }
  for (; i < n; ++i) {
    so_far[i] = so_far[i] > row[i] ? row[i] : so_far[i];
    low[0] = std::min(low[0], so_far[i] + gone[i]);
  }
  return *std::min_element(low, low + 8);
}

enum class Method : int { single, complete, average, centroid, median, ward, weighted };

// The distances of two clusters x and y become those of both together, in y.
TURBO_CLONES void join(Method method, const double* x, double* y, double apart, double nx, double ny, const double* size, i64 n) {
  switch (method) {
    case Method::complete:
      for (i64 i = 0; i < n; ++i) y[i] = x[i] > y[i] ? x[i] : y[i];
      break;
    case Method::average:
      for (i64 i = 0; i < n; ++i) y[i] = (nx * x[i] + ny * y[i]) / (nx + ny);
      break;
    case Method::weighted:
      for (i64 i = 0; i < n; ++i) y[i] = 0.5 * (x[i] + y[i]);
      break;
    default:
      for (i64 i = 0; i < n; ++i) {
        const double t = 1.0 / (nx + ny + size[i]);
        const double sum = (size[i] + nx) * t * x[i] * x[i] + (size[i] + ny) * t * y[i] * y[i] - size[i] * t * apart * apart;
        y[i] = std::sqrt(sum);
      }
  }
}

struct Joined {
  i64 x, y;
  double apart;
};

// The full matrix, infinite on its diagonal.
void full(const double* pairs, i64 n, double* to) {
  constexpr i64 kBlock = 32;
  const auto row = [&](i64 i) { return pairs + n * i - i * (i + 1) / 2 - i - 1; };  // [j] for j > i
  const i64 blocks = (n + kBlock - 1) / kBlock;
  parallel(parts(blocks, n * n) > 1 ? blocks : 1, [&](i64 t) {
    const bool whole = parts(blocks, n * n) == 1;
    for (i64 b = whole ? 0 : t; b < (whole ? blocks : t + 1); ++b) {
      const i64 lo = b * kBlock, hi = std::min(n, lo + kBlock);
      for (i64 from = 0; from < lo; from += kBlock)
        for (i64 j = from; j < std::min(from + kBlock, lo); ++j)
          for (i64 i = lo; i < hi; ++i) to[i * n + j] = row(j)[i];
      for (i64 i = lo; i < hi; ++i) {
        for (i64 j = lo; j < i; ++j) to[i * n + j] = row(j)[i];
        to[i * n + i] = kFar;
        if (i + 1 < n) copy_numbers(row(i) + i + 1, n - i - 1, to + i * n + i + 1);
      }
    }
  });
}

std::vector<Joined> single(const double* d, i64 n) {
  std::vector<Joined> made;
  std::vector<double> gone(static_cast<std::size_t>(n)), so_far(static_cast<std::size_t>(n), kFar);
  i64 x = 0;
  for (i64 k = 0; k + 1 < n; ++k) {
    gone[static_cast<std::size_t>(x)] = kFar;
    const double low = nearer(d + x * n, gone.data(), n, so_far.data());
    if (!(low < kFar)) return {};
    const i64 y = place_of(so_far.data(), gone.data(), n, low);
    made.push_back({x, y, low});
    x = y;
  }
  return made;
}

// The distances of clusters while they are joined. Those of a new cluster are
// written to its own row only: another row takes them from there when it is
// read next, which for most never happens.
class Clusters {
 public:
  Clusters(double* d, i64 n) : n_(n), alive_(n), rows_(z(n)), size_(z(n), 1.0), gone_(z(n)), names_(z(n)), at_(z(n)), made_(z(n), 0), seen_(z(n), 0), before_(z(n) + 1), after_(z(n) + 1) {
    for (i64 i = 0; i < n; ++i) rows_[z(i)] = d + i * n;
    std::iota(names_.begin(), names_.end(), 0);
    std::iota(at_.begin(), at_.end(), 0);
    before_[z(n)] = after_[z(n)] = n;
  }
  i64 count() const { return n_; }
  const double* gone() const { return gone_.data(); }
  bool is_gone(i64 i) const { return gone_[z(i)] != 0; }
  i64 name(i64 i) const { return names_[z(i)]; }
  i64 place(i64 name) const { return at_[z(name)]; }
  // The row of a cluster, up to date but for what is gone.
  const double* row(i64 i) {
    double* mine = rows_[z(i)];
    const i64 end = static_cast<i64>(before_.size()) - 1, seen = seen_[z(i)];
    for (i64 c = before_[z(end)]; c != end && made_[z(c)] > seen; c = before_[z(c)]) mine[c] = rows_[z(c)][i];
    seen_[z(i)] = time_;
    return mine;
  }
  // The new cluster takes the place of y.
  void unite(Method method, i64 x, i64 y, double apart) {
    row(x), row(y);
    join(method, rows_[z(x)], rows_[z(y)], apart, size_[z(x)], size_[z(y)], size_.data(), n_);
    size_[z(y)] += size_[z(x)];
    gone_[z(x)] = kFar;
    if (made_[z(x)]) unlink(x);
    if (made_[z(y)]) unlink(y);
    const i64 end = static_cast<i64>(before_.size()) - 1, last = before_[z(end)];
    before_[z(y)] = last, after_[z(y)] = end;
    after_[z(last)] = before_[z(end)] = y;
    made_[z(y)] = seen_[z(y)] = ++time_;
    if (--alive_ > 64 && alive_ <= n_ - n_ / 4) shorten();
  }

 private:
  static std::size_t z(i64 i) { return static_cast<std::size_t>(i); }
  void unlink(i64 i) {
    after_[z(before_[z(i)])] = after_[z(i)];
    before_[z(after_[z(i)])] = before_[z(i)];
  }
  // Takes out the columns of clusters that are gone. The others stay in order.
  void shorten() {
    std::vector<i64> kept;
    for (i64 i = 0; i < n_; ++i)
      if (!is_gone(i)) kept.push_back(i);
    const i64 m = static_cast<i64>(kept.size());
    ranges(m, parts(m, m * m), [&](i64 lo, i64 hi) {
      for (i64 a = lo; a < hi; ++a) row(kept[z(a)]);
    });
    ranges(m, parts(m, m * m), [&](i64 lo, i64 hi) {
      for (i64 a = lo; a < hi; ++a) {
        double* mine = rows_[z(kept[z(a)])];
        for (i64 b = 0; b < m; ++b) mine[b] = mine[kept[z(b)]];
      }
    });
    for (i64 a = 0; a < m; ++a) {
      const i64 from = kept[z(a)];
      rows_[z(a)] = rows_[z(from)], size_[z(a)] = size_[z(from)], names_[z(a)] = names_[z(from)];
      at_[z(names_[z(a)])] = a;
      gone_[z(a)] = 0, made_[z(a)] = seen_[z(a)] = 0;
    }
    n_ = m, time_ = 0;
    const i64 end = static_cast<i64>(before_.size()) - 1;
    before_[z(end)] = after_[z(end)] = end;
  }

  i64 n_, alive_, time_ = 0;
  std::vector<double*> rows_;
  std::vector<double> size_, gone_;
  std::vector<i64> names_, at_;    // the name at a place, the place of a name
  std::vector<i64> made_, seen_;   // when a cluster was made, when its row was read
  std::vector<i64> before_, after_;  // those made since the start, in order
};

// Chains of nearest neighbours. Empty if a distance is not finite.
std::vector<Joined> chained(double* d, i64 n, Method method) {
  std::vector<Joined> made;
  made.reserve(static_cast<std::size_t>(n));
  Clusters all(d, n);
  std::vector<i64> chain;
  while (static_cast<i64>(made.size()) + 1 < n) {
    if (chain.empty()) {
      i64 i = 0;
      while (all.is_gone(i)) ++i;
      chain.push_back(all.name(i));
    }
    i64 x, y;
    double low;
    for (;;) {
      x = all.place(chain.back());
      const i64 previous = chain.size() > 1 ? all.place(chain[chain.size() - 2]) : -1;
      const double* row = all.row(x);
      y = previous;
      low = y < 0 ? kFar : row[y];
      // Its own distance is infinite, see full().
      const double best = lowest(row, all.gone(), all.count());
      if (best < low) low = best, y = place_of(row, all.gone(), all.count(), low);
      if (!(low < kFar)) return {};
      if (y == previous) break;
      chain.push_back(all.name(y));
    }
    chain.resize(chain.size() - 2);
    if (x > y) std::swap(x, y);
    made.push_back({all.name(x), all.name(y), low});
    all.unite(method, x, y, low);
  }
  return made;
}

// The pairs in the order of their distances, with the numbers that clusters
// get as they are made, and how many points each has.
void write_tree(std::vector<Joined>& made, i64 n, double* out) {
  std::stable_sort(made.begin(), made.end(), [](const Joined& a, const Joined& b) { return a.apart < b.apart; });
  std::vector<i64> parent(static_cast<std::size_t>(2 * n - 1)), size(static_cast<std::size_t>(2 * n - 1), 1);
  std::iota(parent.begin(), parent.end(), 0);
  const auto root = [&](i64 x) {
    while (parent[static_cast<std::size_t>(x)] != x) {
      auto& next = parent[static_cast<std::size_t>(x)];
      next = parent[static_cast<std::size_t>(next)];
      x = next;
    }
    return x;
  };
  for (i64 k = 0; k + 1 < n; ++k) {
    const Joined& one = made[static_cast<std::size_t>(k)];
    const i64 a = root(one.x), b = root(one.y), both = n + k;
    parent[static_cast<std::size_t>(a)] = parent[static_cast<std::size_t>(b)] = both;
    size[static_cast<std::size_t>(both)] = size[static_cast<std::size_t>(a)] + size[static_cast<std::size_t>(b)];
    out[4 * k] = static_cast<double>(std::min(a, b));
    out[4 * k + 1] = static_cast<double>(std::max(a, b));
    out[4 * k + 2] = one.apart;
    out[4 * k + 3] = static_cast<double>(size[static_cast<std::size_t>(both)]);
  }
}

// The tree of n points from the distances of all pairs. False if left undone.
bool tree(const py::array& pairs, i64 n, int method, py::array& out) {
  const auto way = static_cast<Method>(method);
  if (way != Method::single && way != Method::complete && way != Method::average && way != Method::ward && way != Method::weighted) return false;
  if (n < 2 || !is_type<double>(pairs) || !plain(pairs) || pairs.ndim() != 1 || pairs.size() != n * (n - 1) / 2) return false;
  if (!is_type<double>(out) || !plain(out) || !out.writeable() || out.ndim() != 2 || out.shape(0) != n - 1 || out.shape(1) != 4) return false;
  const auto* from = static_cast<const double*>(pairs.data());
  auto* to = static_cast<double*>(out.mutable_data());
  const py::gil_scoped_release free;
  const Held held(n * n);
  full(from, n, held.get());
  auto made = way == Method::single ? single(held.get(), n) : chained(held.get(), n, way);
  if (static_cast<i64>(made.size()) != n - 1) return false;
  write_tree(made, n, to);
  return true;
}

}  // namespace

void add_tree(py::module_& m) { m.def("cluster_tree", &tree, py::arg("pairs"), py::arg("n"), py::arg("method"), py::arg("out").noconvert()); }

}  // namespace turbosci
