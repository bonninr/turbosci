// Graphs as sparse matrices: connected parts, and the lengths of the shortest
// ways. Neither depends on the order in which the edges are looked at.
#include <atomic>
#include <cmath>
#include <limits>
#include <queue>
#include <vector>

#include "arrays.h"
#include "lines.h"

namespace turbosci {
namespace {

using std::size_t;
using i32 = std::int32_t;

bool is_line(const py::array& x) { return x.ndim() == 1 && (x.flags() & py::array::c_style) && (x.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_) && x.dtype().byteorder() != '>'; }
template <class I>
bool holds(const py::array& x) {
  return is_line(x) && x.dtype().kind() == 'i' && x.itemsize() == sizeof(I);
}

// Parts of n nodes: every node knows one with a lower number in its part, and
// the lowest knows itself.
class Forest {
 public:
  explicit Forest(i64 n) : up_(static_cast<size_t>(n)) {
    for (i64 i = 0; i < n; ++i) up_[static_cast<size_t>(i)].store(static_cast<i32>(i), std::memory_order_relaxed);
  }
  i32 top(i32 x) {
    for (;;) {
      const i32 above = at(x).load(std::memory_order_relaxed), next = at(above).load(std::memory_order_relaxed);
      if (above == next) return above;
      at(x).store(next, std::memory_order_relaxed);  // a node above stays above
      x = next;
    }
  }
  void unite(i32 a, i32 b) {
    for (;;) {
      a = top(a), b = top(b);
      if (a == b) return;
      if (a < b) std::swap(a, b);
      i32 expected = a;
      if (at(a).compare_exchange_strong(expected, b, std::memory_order_relaxed)) return;
    }
  }

 private:
  std::atomic<i32>& at(i32 x) { return up_[static_cast<size_t>(x)]; }
  std::vector<std::atomic<i32>> up_;
};

// Parts of a graph without directions, numbered by their first node; -1 where
// scipy is to do the work. `by_rows`: `row` has where each row starts.
i64 components(i64 n, bool by_rows, const py::array& row, const py::array& column, py::array_t<i32, py::array::c_style>& label) {
  if (n < 1 || n >= std::numeric_limits<i32>::max() || label.size() != n) return -1;
  i32* out = label.mutable_data();
  const auto run = [&](auto type) -> i64 {
    using I = decltype(type);
    if (!holds<I>(row) || !holds<I>(column)) return -1;
    const I *r = static_cast<const I*>(row.data()), *c = static_cast<const I*>(column.data());
    if (by_rows ? row.size() != n + 1 || r[0] != 0 || r[n] < 0 || r[n] > column.size() : row.size() != column.size()) return -1;
    const i64 edges = by_rows ? static_cast<i64>(r[n]) : row.size();
    const py::gil_scoped_release free;
    if (by_rows)
      for (i64 i = 0; i < n; ++i)
        if (r[i] > r[i + 1]) return -1;
    Forest forest(n);
    std::atomic<bool> good{true};
    const auto ok = [&](I x) { return x >= 0 && static_cast<i64>(x) < n; };
    const i64 many = parts(edges, edges, i64{1} << 13);
    parallel(many, [&](i64 t) {
      const i64 lo = edges * t / many, hi = edges * (t + 1) / many;
      i64 line = by_rows ? std::upper_bound(r, r + n + 1, static_cast<I>(lo)) - r - 1 : 0;
      for (i64 k = lo; k < hi; ++k) {
        if (by_rows)
          while (r[line + 1] <= k) ++line;
        const I a = by_rows ? static_cast<I>(line) : r[k], b = c[k];
        if (!ok(a) || !ok(b)) {
          good = false;
          return;
        }
        forest.unite(static_cast<i32>(a), static_cast<i32>(b));
      }
    });
    if (!good) return -1;
    ranges(n, parts(n, n), [&](i64 lo, i64 hi) {
      for (i64 i = lo; i < hi; ++i) out[i] = forest.top(static_cast<i32>(i));
    });
    i32 count = 0;
    for (i64 i = 0; i < n; ++i) out[i] = out[i] == i ? count++ : out[out[i]];  // the first of a part comes first
    return count;
  };
  return row.itemsize() == 4 ? run(i32{}) : run(i64{});
}

struct Graph {
  i64 n;
  const i32 *start, *to;
  const double* length;  // or null for 1
};

// How many edges each node is away from `from`, a level at a time.
void levels(const Graph& g, i32 from, double limit, double* out, bool threads) {
  constexpr i64 kFew = i64{1} << 12;
  std::vector<std::atomic<std::uint8_t>> seen(static_cast<size_t>(g.n));
  std::vector<i32> now{from}, next;
  seen[static_cast<size_t>(from)].store(1, std::memory_order_relaxed);
  out[from] = 0;
  for (double away = 1; !now.empty() && away <= limit; ++away) {
    const auto visit = [&](i32 a, std::vector<i32>& found, bool alone) {
      for (i32 k = g.start[a]; k < g.start[a + 1]; ++k) {
        const i32 b = g.to[k];
        auto& mark = seen[static_cast<size_t>(b)];
        if (mark.load(std::memory_order_relaxed)) continue;
        if (alone) mark.store(1, std::memory_order_relaxed);
        else if (mark.exchange(1, std::memory_order_relaxed)) continue;
        out[b] = away;
        found.push_back(b);
      }
    };
    const i64 size = static_cast<i64>(now.size());
    next.clear();
    if (!threads || size < kFew) {
      for (const i32 a : now) visit(a, next, true);
    } else {
      const i64 many = std::min<i64>(size / 256, i64{4} * api().threads());
      std::vector<std::vector<i32>> found(static_cast<size_t>(many));
      parallel(many, [&](i64 t) {
        for (i64 k = size * t / many; k < size * (t + 1) / many; ++k) visit(now[static_cast<size_t>(k)], found[static_cast<size_t>(t)], false);
      });
      for (const auto& part : found) next.insert(next.end(), part.begin(), part.end());
    }
    now.swap(next);
  }
}

// Dijkstra's lengths. The lowest sum of edges, added up from the start, is the
// same whatever way of equal length comes first.
void lengths(const Graph& g, i32 from, double limit, double* out) {
  using Item = std::pair<double, i32>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  out[from] = 0;
  open.push({0.0, from});
  while (!open.empty()) {
    const auto [away, a] = open.top();
    open.pop();
    if (away > out[a]) continue;
    for (i32 k = g.start[a]; k < g.start[a + 1]; ++k) {
      const double all = away + g.length[k];
      const i32 b = g.to[k];
      if (all <= limit && all < out[b]) out[b] = all, open.push({all, b});
    }
  }
}

// The lengths of the shortest ways from some nodes to all, a row for each.
bool shortest(const py::array_t<i32, py::array::c_style>& start, const py::array_t<i32, py::array::c_style>& to, const py::object& length, const py::array_t<i32, py::array::c_style>& from, double limit, py::array_t<double, py::array::c_style>& out) {
  Graph g{static_cast<i64>(start.size()) - 1, start.data(), to.data(), nullptr};
  const i64 rows = from.size();
  if (g.n < 1 || out.size() != rows * g.n || g.start[0] != 0 || g.start[g.n] > to.size()) return false;
  py::array_t<double, py::array::c_style> lengths_of;
  if (!length.is_none()) {
    lengths_of = length.cast<py::array_t<double, py::array::c_style>>();
    if (lengths_of.size() < g.start[g.n]) return false;
    g.length = lengths_of.data();
  }
  const i32* sources = from.data();
  double* made = out.mutable_data();
  const py::gil_scoped_release free;
  for (i64 i = 0; i < g.n; ++i)
    if (g.start[i] > g.start[i + 1]) return false;
  for (i64 k = 0; k < g.start[g.n]; ++k)
    if (g.to[k] < 0 || g.to[k] >= g.n) return false;
  for (i64 r = 0; r < rows; ++r)
    if (sources[r] < 0 || sources[r] >= g.n) return false;
  const bool inside = !g.length && rows * 4 < api().threads();
  const auto one = [&](i64 r) {
    double* row = made + r * g.n;
    std::fill(row, row + g.n, std::numeric_limits<double>::infinity());
    if (g.length) lengths(g, sources[r], limit, row);
    else levels(g, sources[r], limit, row, inside);
  };
  if (inside)
    for (i64 r = 0; r < rows; ++r) one(r);
  else
    parallel(rows, one);
  return true;
}

}  // namespace

void add_graph(py::module_& m) {
  m.def("components", &components, py::arg("n"), py::arg("by_rows"), py::arg("row"), py::arg("column"), py::arg("label").noconvert());
  m.def("shortest", &shortest, py::arg("start").noconvert(), py::arg("to").noconvert(), py::arg("length"), py::arg("from").noconvert(), py::arg("limit"), py::arg("out").noconvert());
}

}  // namespace turbosci
