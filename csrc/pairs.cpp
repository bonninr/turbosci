// Pairs of points of k-d trees that are near each other: counted for some
// distances, or listed. The way through both trees and the bounds of their
// nodes are those of scipy's cKDTree, for Euclidean distances without a
// periodic box; the pairs of nodes far down are shared among the threads.
#include <cmath>
#include <limits>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "lines.h"

namespace turbosci {
namespace {

using std::size_t;
using Numbers = py::array_t<double, py::array::c_style>;
using Places = py::array_t<i64, py::array::c_style>;
constexpr i64 kMostAxes = 8;

struct Node {  // as in ckdtree_decl.h
  i64 axis, children;
  double split;
  i64 begin, end;
  const void *less_at, *greater_at;
  i64 less, greater;
  bool leaf() const { return axis == -1; }
};
static_assert(sizeof(Node) == 72);

struct Tree {
  std::vector<Node> nodes;
  std::vector<double> x;  // the points in the order of the tree, an axis after the other
  const i64* index;
  const double *low, *high;
  i64 n, axes;

  const Node& less(const Node& a) const { return nodes[static_cast<size_t>(a.less)]; }
  const Node& greater(const Node& a) const { return nodes[static_cast<size_t>(a.greater)]; }

  bool take(const py::bytes& buffer, const Numbers& points, const Places& order, const Numbers& lows, const Numbers& highs) {
    const std::string_view bytes = buffer;
    if (bytes.empty() || bytes.size() % sizeof(Node) || points.ndim() != 2) return false;
    n = points.shape(0), axes = points.shape(1);
    if (n < 1 || axes < 1 || axes > kMostAxes || order.size() != n || lows.size() != axes || highs.size() != axes) return false;
    nodes.resize(bytes.size() / sizeof(Node));
    std::memcpy(nodes.data(), bytes.data(), bytes.size());
    index = order.data(), low = lows.data(), high = highs.data();
    const i64 many = static_cast<i64>(nodes.size());
    for (i64 k = 0; k < many; ++k) {  // children come after their parent
      const Node& a = nodes[static_cast<size_t>(k)];
      if (a.begin < 0 || a.end < a.begin || a.end > n || a.axis < -1 || a.axis >= axes) return false;
      if (!a.leaf() && (a.less <= k || a.less >= many || a.greater <= k || a.greater >= many)) return false;
    }
    const double* from = points.data();
    x.resize(static_cast<size_t>(n * axes));
    for (i64 k = 0; k < n; ++k) {
      if (index[k] < 0 || index[k] >= n) return false;
      for (i64 j = 0; j < axes; ++j) x[static_cast<size_t>(j * n + k)] = from[index[k] * axes + j];
    }
    return true;
  }
};

double larger(double a, double b) { return a > b ? a : b; }

// Two boxes, and how near and far apart their points may be.
struct Boxes {
  double low[2][kMostAxes], high[2][kMostAxes], nearest, farthest;

  void between(i64 k, double& least, double& most) const {
    least = larger(0., larger(low[0][k] - high[1][k], low[1][k] - high[0][k]));
    most = larger(high[0][k] - low[1][k], high[1][k] - low[0][k]);
    least *= least, most *= most;
  }
  void measure(i64 axes) {
    nearest = farthest = 0.;
    for (i64 k = 0; k < axes; ++k) {
      double least, most;
      between(k, least, most);
      nearest += least, farthest += most;
    }
  }
  // The half of box `which` below or above the split of a node.
  Boxes half(int which, bool upper, const Node& node, i64 axes, double limit) const {
    Boxes b = *this;
    double min1, max1, min2, max2;
    between(node.axis, min1, max1);
    (upper ? b.low : b.high)[which][node.axis] = node.split;
    b.between(node.axis, min2, max2);
    // Sums and differences only where they are not mostly rounding.
    if (nearest < limit || farthest < limit || (min1 != 0 && min1 < limit) || max1 < limit || (min2 != 0 && min2 < limit) || max2 < limit) b.measure(axes);
    else b.nearest += min2 - min1, b.farthest += max2 - max1;
    return b;
  }
};

// Squares of the distances of point i to points lo ... hi of another tree.
TURBO_CLONES void squares(const double* a, i64 na, i64 i, const double* b, i64 nb, i64 lo, i64 hi, i64 axes, double* out) {
  const i64 m = hi - lo;
  if (axes < 4) {
    std::fill(out, out + m, 0.0);
    for (i64 k = 0; k < axes; ++k) {
      const double v = a[k * na + i];
      const double* w = b + k * nb + lo;
      for (i64 j = 0; j < m; ++j) out[j] += (v - w[j]) * (v - w[j]);
    }
    return;
  }
  const auto square = [&](i64 k, i64 j) TURBO_LAMBDA {
    const double d = a[k * na + i] - b[k * nb + lo + j];
    return d * d;
  };
  for (i64 j = 0; j < m; ++j) {
    double sums[4];
    for (i64 k = 0; k < 4; ++k) sums[k] = 0. + square(k, j);
    i64 k = 4;
    for (; k + 4 <= axes; k += 4)
      for (i64 l = 0; l < 4; ++l) sums[l] += square(k + l, j);
    double sum = sums[0] + sums[1] + sums[2] + sums[3];
    for (; k < axes; ++k) sum += square(k, j);
    out[j] = sum;
  }
}
TURBO_CLONES i64 count_below(const double* x, i64 n, double limit) {
  i64 count = 0;
  for (i64 i = 0; i < n; ++i) count += x[i] <= limit;
  return count;
}

// ---- Counting ---------------------------------------------------------------

struct Counting {
  const Tree &a, &b;
  const double* r;  // squares of the distances asked for, in order
  bool cumulative;
  double limit;
  i64 small;  // pairs of nodes with fewer pairs of points are tasks

  struct Task {
    Boxes boxes;
    const Node *p, *q;
    const double *begin, *end;
  };

  // `tasks`: where to put what is small, or null to do it here.
  void visit(const Boxes& boxes, const Node& p, const Node& q, const double* begin, const double* end, i64* found, std::vector<Task>* tasks, double* spare) const {
    const double* first = std::lower_bound(begin, end, boxes.nearest);
    const double* last = std::lower_bound(begin, end, boxes.farthest);
    if (cumulative) {
      for (const double* i = last; i < end; ++i) found[i - r] += p.children * q.children;
    } else if (first == last) {
      found[first - r] += p.children * q.children;
    }
    begin = first, end = last;
    if (begin == end) return;
    if (tasks && p.children * q.children <= small) {
      tasks->push_back({boxes, &p, &q, begin, end});
      return;
    }
    const i64 axes = a.axes;
    if (p.leaf() && q.leaf()) {
      const i64 m = q.end - q.begin;
      for (i64 i = p.begin; i < p.end; ++i) {
        squares(a.x.data(), a.n, i, b.x.data(), b.n, q.begin, q.end, axes, spare);
        if (cumulative)
          for (const double* l = begin; l < end; ++l) found[l - r] += count_below(spare, m, *l);
        else
          for (i64 j = 0; j < m; ++j) ++found[std::lower_bound(begin, end, spare[j]) - r];
      }
      return;
    }
    const auto next = [&](const Boxes& c, const Node& s, const Node& t) {
      visit(c, s, t, begin, end, found, tasks, spare);
    };
    if (p.leaf()) {
      next(boxes.half(1, false, q, axes, limit), p, b.less(q));
      next(boxes.half(1, true, q, axes, limit), p, b.greater(q));
    } else if (q.leaf()) {
      next(boxes.half(0, false, p, axes, limit), a.less(p), q);
      next(boxes.half(0, true, p, axes, limit), a.greater(p), q);
    } else {
      for (const bool upper : {false, true}) {
        const Boxes one = boxes.half(0, upper, p, axes, limit);
        const Node& s = upper ? a.greater(p) : a.less(p);
        next(one.half(1, false, q, axes, limit), s, b.less(q));
        next(one.half(1, true, q, axes, limit), s, b.greater(q));
      }
    }
  }
};

i64 widest(const Tree& t) {
  i64 most = 1;
  for (const Node& a : t.nodes)
    if (a.leaf()) most = std::max(most, a.end - a.begin);
  return most;
}
Boxes start(const Tree& a, const Tree& b) {
  Boxes boxes{};
  for (i64 k = 0; k < a.axes; ++k) boxes.low[0][k] = a.low[k], boxes.high[0][k] = a.high[k], boxes.low[1][k] = b.low[k], boxes.high[1][k] = b.high[k];
  boxes.measure(a.axes);
  return boxes;
}

using State = std::tuple<py::bytes, Numbers, Places, Numbers, Numbers>;

bool taken(Tree& t, const State& s) { return t.take(std::get<0>(s), std::get<1>(s), std::get<2>(s), std::get<3>(s), std::get<4>(s)); }

bool count_pairs(const State& one, const State& other, const Numbers& squares_of, bool cumulative, Places& out) {
  Tree a, b;
  if (!taken(a, one) || !taken(b, other) || a.axes != b.axes || out.size() != squares_of.size() + 1) return false;
  const double* r = squares_of.data();
  const i64 queries = squares_of.size();
  i64* to = out.mutable_data();
  const py::gil_scoped_release free;
  const Boxes boxes = start(a, b);
  if (!std::isfinite(boxes.farthest)) return false;
  const Counting counting{a, b, r, cumulative, boxes.farthest, std::max<i64>(i64{1} << 10, a.n * b.n >> 12)};
  std::vector<Counting::Task> tasks;
  std::fill(to, to + queries + 1, 0);
  const auto wide = static_cast<size_t>(widest(b));
  std::vector<double> spare(wide);
  counting.visit(boxes, a.nodes[0], b.nodes[0], r, r + queries, to, &tasks, spare.data());
  const i64 many = static_cast<i64>(tasks.size()), count = std::min(many, i64{8} * api().threads());
  std::vector<std::vector<i64>> found(static_cast<size_t>(count));
  std::atomic<i64> next{0};
  parallel(count, [&](i64 t) {
    auto& mine = found[static_cast<size_t>(t)];
    mine.assign(static_cast<size_t>(queries + 1), 0);
    std::vector<double> room_for(wide);
    for (i64 k = next++; k < many; k = next++) {
      const auto& task = tasks[static_cast<size_t>(k)];
      counting.visit(task.boxes, *task.p, *task.q, task.begin, task.end, mine.data(), nullptr, room_for.data());
    }
  });
  for (const auto& part : found)
    for (size_t k = 0; k < part.size(); ++k) to[k] += part[k];
  return true;
}

// ---- Listing ----------------------------------------------------------------

struct Listing {
  const Tree& a;
  double most, limit;  // the square of the distance
  i64 small;

  using Found = std::vector<i64>;
  struct Task {
    Boxes boxes;
    const Node *p, *q;
    bool all;
  };

  void add(Found& found, i64 i, i64 j) const {
    const i64 s = a.index[i], t = a.index[j];
    found.push_back(std::min(s, t));
    found.push_back(std::max(s, t));
  }
  void visit_all(const Node& p, const Node& q, Found& found, std::vector<Task>* tasks) const {
    if (tasks && p.children * q.children <= small) {
      tasks->push_back({{}, &p, &q, true});
    } else if (p.leaf()) {
      if (q.leaf()) {
        for (i64 i = p.begin; i < p.end; ++i)
          for (i64 j = &p == &q ? i + 1 : q.begin; j < q.end; ++j) add(found, i, j);
      } else {
        visit_all(p, a.less(q), found, tasks);
        visit_all(p, a.greater(q), found, tasks);
      }
    } else if (&p == &q) {
      visit_all(a.less(p), a.less(q), found, tasks);
      visit_all(a.less(p), a.greater(q), found, tasks);
      visit_all(a.greater(p), a.greater(q), found, tasks);
    } else {
      visit_all(a.less(p), q, found, tasks);
      visit_all(a.greater(p), q, found, tasks);
    }
  }
  void visit(const Boxes& boxes, const Node& p, const Node& q, Found& found, std::vector<Task>* tasks, double* spare) const {
    if (boxes.nearest > most) return;
    if (boxes.farthest < most) return visit_all(p, q, found, tasks);
    if (tasks && p.children * q.children <= small) {
      tasks->push_back({boxes, &p, &q, false});
      return;
    }
    const i64 axes = a.axes;
    if (p.leaf() && q.leaf()) {
      for (i64 i = p.begin; i < p.end; ++i) {
        const i64 lo = &p == &q ? i + 1 : q.begin;
        if (lo >= q.end) continue;
        squares(a.x.data(), a.n, i, a.x.data(), a.n, lo, q.end, axes, spare);
        for (i64 j = lo; j < q.end; ++j)
          if (spare[j - lo] <= most) add(found, i, j);
      }
      return;
    }
    if (p.leaf()) {
      visit(boxes.half(1, false, q, axes, limit), p, a.less(q), found, tasks, spare);
      visit(boxes.half(1, true, q, axes, limit), p, a.greater(q), found, tasks, spare);
    } else if (q.leaf()) {
      visit(boxes.half(0, false, p, axes, limit), a.less(p), q, found, tasks, spare);
      visit(boxes.half(0, true, p, axes, limit), a.greater(p), q, found, tasks, spare);
    } else {
      for (const bool upper : {false, true}) {
        const Boxes one = boxes.half(0, upper, p, axes, limit);
        const Node& s = upper ? a.greater(p) : a.less(p);
        if (!upper || &p != &q) visit(one.half(1, false, q, axes, limit), s, a.less(q), found, tasks, spare);
        visit(one.half(1, true, q, axes, limit), s, a.greater(q), found, tasks, spare);
      }
    }
  }
};

// The pairs within a distance in the order of scipy, or None.
py::object list_pairs(const State& state, double radius) {
  Tree a;
  if (!taken(a, state)) return py::none();
  std::vector<std::vector<i64>> found;
  std::vector<i64> ends;
  {
    const py::gil_scoped_release free;
    const Boxes boxes = start(a, a);
    if (!std::isfinite(boxes.farthest)) goto undone;
    const Listing listing{a, radius * radius, boxes.farthest, std::max<i64>(i64{1} << 10, a.n * a.n >> 14)};
    std::vector<Listing::Task> tasks;
    const auto wide = static_cast<size_t>(widest(a));
    std::vector<double> spare(wide);
    std::vector<i64> none;
    listing.visit(boxes, a.nodes[0], a.nodes[0], none, &tasks, spare.data());
    if (!none.empty()) goto undone;
    const i64 many = static_cast<i64>(tasks.size()), count = std::min(many, i64{8} * api().threads());
    found.resize(static_cast<size_t>(count));
    parallel(count, [&](i64 t) {
      std::vector<double> room_for(wide);
      for (i64 k = many * t / count; k < many * (t + 1) / count; ++k) {
        const auto& task = tasks[static_cast<size_t>(k)];
        if (task.all) listing.visit_all(*task.p, *task.q, found[static_cast<size_t>(t)], nullptr);
        else listing.visit(task.boxes, *task.p, *task.q, found[static_cast<size_t>(t)], nullptr, room_for.data());
      }
    });
    ends.assign(1, 0);
    for (const auto& part : found) ends.push_back(ends.back() + static_cast<i64>(part.size()));
  }
  {
    Places out({static_cast<py::ssize_t>(ends.back() / 2), py::ssize_t{2}});
    i64* to = out.mutable_data();
    const py::gil_scoped_release free;
    parallel(static_cast<i64>(found.size()), [&](i64 t) {
      const auto& part = found[static_cast<size_t>(t)];
      std::copy(part.begin(), part.end(), to + ends[static_cast<size_t>(t)]);
    });
    const py::gil_scoped_acquire hold;
    return out;
  }
undone:
  return py::none();
}

}  // namespace

void add_pairs(py::module_& m) {
  m.def("count_pairs", &count_pairs, py::arg("a"), py::arg("b"), py::arg("squares"), py::arg("cumulative"), py::arg("out").noconvert());
  m.def("list_pairs", &list_pairs, py::arg("tree"), py::arg("radius"));
}

}  // namespace turbosci
