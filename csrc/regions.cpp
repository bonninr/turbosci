// Regions of an image: their numbers, the sums over each, filling them, and
// how far each point is from the nearest one outside. Whole numbers all the
// way but for the sums, which add up in the order of the points as numpy's do.
#include <cmath>
#include <limits>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "lines.h"

namespace turbosci {
namespace {

using Bytes = std::uint8_t;

bool is_bool(const py::array& x) { return x.dtype().kind() == 'b' && plain(x); }
template <class T>
bool is_whole(const py::array& x) {
  return x.dtype().kind() == 'i' && x.itemsize() == sizeof(T) && x.dtype().byteorder() != '>' && plain(x);
}

// ---- Runs of points that are set ------------------------------------------

// Bit k says whether byte k of 64 is set.
inline std::uint64_t bits_of(const Bytes* p) {
  std::uint64_t made = 0;
  for (int k = 0; k < 8; ++k) {
    std::uint64_t w;
    std::memcpy(&w, p + 8 * k, 8);
    if (!w) continue;
    // The top bit of each byte that is not zero, then all eight in a row.
    w = (((w & 0x7f7f7f7f7f7f7f7f) + 0x7f7f7f7f7f7f7f7f) | w) >> 7 & 0x0101010101010101;
    made |= (w * 0x0102040810204080 >> 56) << (8 * k);
  }
  return made;
}

inline int lowest(std::uint64_t w) {
#if defined(__GNUC__)
  return __builtin_ctzll(w);
#else
  unsigned long at;
  _BitScanForward64(&at, w);
  return static_cast<int>(at);
#endif
}

struct Run {
  std::int32_t from, to;
};

void runs_of(const Bytes* row, i64 n, std::vector<Run>& out) {
  std::uint64_t before = 0;
  for (i64 i = 0; i < n; i += 64) {
    std::uint64_t w;
    if (n - i >= 64) w = bits_of(row + i);
    else {
      Bytes last[64] = {};
      std::memcpy(last, row + i, static_cast<std::size_t>(n - i));
      w = bits_of(last);
    }
    // Where a point differs from the one before it.
    std::uint64_t turns = w ^ (w << 1 | before);
    before = w >> 63;
    for (; turns; turns &= turns - 1) {
      const int k = lowest(turns);
      if (w >> k & 1) out.push_back({static_cast<std::int32_t>(i + k), static_cast<std::int32_t>(n)});
      else out.back().to = static_cast<std::int32_t>(i + k);
    }
  }
}

// Rows before a row that touch it, straight or also across a corner.
struct Near {
  std::vector<i64> step;  // for every axis but the last
  i64 back;               // how many rows before
  std::int32_t reach;
};

class Regions {
 public:
  // The structure has three points along each axis, and is symmetric. False
  // if it is one that takes other loops.
  bool set(const py::array& x, const py::array& structure) {
    const auto d = x.ndim();
    if (!is_bool(x) || !is_bool(structure) || structure.ndim() != d) return false;
    for (py::ssize_t k = 0; k < d; ++k)
      if (structure.shape(k) != 3) return false;
    n_ = x.shape(d - 1), rows_ = x.size() / n_;
    if (x.size() >= std::numeric_limits<std::int32_t>::max()) return false;
    for (py::ssize_t k = 0; k + 1 < d; ++k) shape_.push_back(x.shape(k));
    const auto* s = static_cast<const Bytes*>(structure.data());
    const i64 around = structure.size() / 3, centre = around / 2;
    const auto line = [&](i64 r) { return (s[3 * r] != 0) << 2 | (s[3 * r + 1] != 0) << 1 | (s[3 * r + 2] != 0); };
    if (line(centre) != 7) return false;
    for (i64 r = 0; r < centre; ++r) {
      const int one = line(r), other = line(around - 1 - r);
      if (one != other || (one != 0 && one != 2 && one != 7)) return false;
      if (one == 0) continue;
      Near near{std::vector<i64>(shape_.size()), 0, one == 7};
      for (i64 k = static_cast<i64>(shape_.size()) - 1, rest = r, step = 1; k >= 0; --k) {
        near.step[static_cast<std::size_t>(k)] = rest % 3 - 1;
        near.back -= (rest % 3 - 1) * step;
        rest /= 3, step *= shape_[static_cast<std::size_t>(k)];
      }
      near_.push_back(near);
    }
    from_ = static_cast<const Bytes*>(x.data());
    return true;
  }

  // Finds the runs and joins those that touch. Afterwards root(run) is the
  // first run of its region.
  void find() {
    const i64 count = parts(rows_, rows_ * n_, i64{1} << 16);
    std::vector<std::vector<Run>> found(static_cast<std::size_t>(count));
    start_ = std::vector<i64>(static_cast<std::size_t>(rows_ + 1));
    parallel(count, [&](i64 t) {
      auto& mine = found[static_cast<std::size_t>(t)];
      for (i64 r = rows_ * t / count; r < rows_ * (t + 1) / count; ++r) {
        runs_of(from_ + r * n_, n_, mine);
        start_[static_cast<std::size_t>(r + 1)] = static_cast<i64>(mine.size());
      }
    });
    std::vector<i64> base(static_cast<std::size_t>(count + 1));
    for (i64 t = 0; t < count; ++t) base[static_cast<std::size_t>(t + 1)] = base[static_cast<std::size_t>(t)] + static_cast<i64>(found[static_cast<std::size_t>(t)].size());
    size_ = base.back();
    runs_ = room<Run>(size_ + 1), root_ = room<std::int32_t>(size_ + 1);
    parallel(count, [&](i64 t) {
      const auto& mine = found[static_cast<std::size_t>(t)];
      const i64 first = base[static_cast<std::size_t>(t)], lo = rows_ * t / count, hi = rows_ * (t + 1) / count;
      std::copy(mine.begin(), mine.end(), runs_.get() + first);
      for (i64 k = 0; k < static_cast<i64>(mine.size()); ++k) root_[first + k] = static_cast<std::int32_t>(first + k);
      for (i64 r = lo; r < hi; ++r) start_[static_cast<std::size_t>(r + 1)] += first;
    });
    parallel(count, [&](i64 t) { join(rows_ * t / count, rows_ * (t + 1) / count, rows_ * t / count, true); });
    i64 most = 0;
    for (const auto& near : near_) most = std::max(most, near.back);
    for (i64 t = 1; t < count; ++t) {
      const i64 lo = rows_ * t / count;
      join(lo, std::min(rows_ * (t + 1) / count, lo + most), lo, false);
    }
  }

  std::int32_t root(std::int32_t k) const {
    while (root_[k] != k) k = root_[k] = root_[root_[k]];
    return k;
  }
  i64 size() const { return size_; }
  i64 rows() const { return rows_; }
  i64 length() const { return n_; }
  const Run& run(i64 k) const { return runs_[k]; }
  i64 start(i64 row) const { return start_[static_cast<std::size_t>(row)]; }

 private:
  // Joins the runs of rows lo ... hi - 1 with the rows before them, those from
  // `edge` on or those before it.
  void join(i64 lo, i64 hi, i64 edge, bool inside) {
    std::vector<i64> at(shape_.size());
    for (i64 r = lo; r < hi; ++r) {
      for (i64 k = static_cast<i64>(shape_.size()) - 1, rest = r; k >= 0; --k) {
        at[static_cast<std::size_t>(k)] = rest % shape_[static_cast<std::size_t>(k)];
        rest /= shape_[static_cast<std::size_t>(k)];
      }
      for (const auto& near : near_) {
        const i64 q = r - near.back;
        if (q < 0 || (q >= edge) != inside) continue;
        bool there = true;
        for (std::size_t k = 0; k < at.size(); ++k) there &= at[k] + near.step[k] >= 0 && at[k] + near.step[k] < shape_[k];
        if (there) touch(start(q), start(q + 1), start(r), start(r + 1), near.reach);
      }
    }
  }
  void touch(i64 a, i64 a_end, i64 b, i64 b_end, std::int32_t reach) {
    while (a < a_end && b < b_end) {
      if (runs_[a].to + reach <= runs_[b].from) ++a;
      else if (runs_[b].to + reach <= runs_[a].from) ++b;
      else {
        const auto one = root(static_cast<std::int32_t>(a)), other = root(static_cast<std::int32_t>(b));
        if (one < other) root_[other] = one;
        else root_[one] = other;
        if (runs_[a].to < runs_[b].to) ++a;
        else ++b;
      }
    }
  }

  i64 n_ = 0, rows_ = 0, size_ = 0;
  std::vector<i64> shape_, start_;
  std::vector<Near> near_;
  const Bytes* from_ = nullptr;
  std::unique_ptr<Run[]> runs_;
  std::unique_ptr<std::int32_t[]> root_;
};

// The regions of x numbered by their first point, 0 elsewhere. Returns how
// many there are, or -1 if left undone.
i64 label(const py::array& x, const py::array& structure, py::array& out) {
  Regions regions;
  if (!is_whole<std::int32_t>(out) || !out.writeable() || out.ndim() != x.ndim() || !std::equal(x.shape(), x.shape() + x.ndim(), out.shape())) return -1;
  if (!regions.set(x, structure)) return -1;
  auto* to = static_cast<std::int32_t*>(out.mutable_data());
  const py::gil_scoped_release free;
  regions.find();
  const auto number = room<std::int32_t>(regions.size() + 1);
  std::int32_t count = 0;
  for (std::int32_t k = 0; k < regions.size(); ++k) {
    const auto root = regions.root(k);
    number[k] = root == k ? ++count : number[root];
  }
  const i64 n = regions.length();
  ranges(regions.rows(), parts(regions.rows(), regions.rows() * n, i64{1} << 16), [&](i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r) {
      i64 at = 0;
      std::int32_t* row = to + r * n;
      for (i64 k = regions.start(r); k < regions.start(r + 1); ++k) {
        const Run run = regions.run(k);
        std::fill(row + at, row + run.from, 0);
        std::fill(row + run.from, row + run.to, number[k]);
        at = run.to;
      }
      std::fill(row + at, row + n, 0);
    }
  });
  return count;
}

// The end of erosion or dilation over and over: where a region of the mask
// has a point of this value, all of it gets it.
bool fill_regions(const py::array& mask, const py::array& structure, py::array& out, bool value) {
  Regions regions;
  if (!is_bool(out) || !out.writeable() || out.ndim() != mask.ndim() || !std::equal(mask.shape(), mask.shape() + mask.ndim(), out.shape())) return false;
  if (!regions.set(mask, structure)) return false;
  auto* to = static_cast<Bytes*>(out.mutable_data());
  const py::gil_scoped_release free;
  regions.find();
  const i64 n = regions.length(), count = parts(regions.rows(), regions.rows() * n, i64{1} << 16);
  const auto has = room<Bytes>(regions.size() + 1);
  ranges(regions.rows(), count, [&](i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r)
      for (i64 k = regions.start(r); k < regions.start(r + 1); ++k) {
        const Run run = regions.run(k);
        has[k] = std::memchr(to + r * n + run.from, value, static_cast<std::size_t>(run.to - run.from)) != nullptr;
      }
  });
  // The first run of a region comes before the others.
  for (std::int32_t k = 0; k < regions.size(); ++k) has[regions.root(k)] |= has[k];
  for (std::int32_t k = 0; k < regions.size(); ++k) has[k] = has[regions.root(k)];
  ranges(regions.rows(), count, [&](i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r)
      for (i64 k = regions.start(r); k < regions.start(r + 1); ++k)
        if (has[k]) std::memset(to + r * n + regions.run(k).from, value, static_cast<std::size_t>(regions.run(k).to - regions.run(k).from));
  });
  return true;
}

// The place of a point along each axis.
void place_of(const std::vector<i64>& shape, i64 at, std::vector<i64>& place) {
  for (std::size_t k = shape.size(); k-- > 0; at /= shape[k]) place[k] = at % shape[k];
}

// ---- Distances ------------------------------------------------------------

constexpr std::int32_t kNone = std::numeric_limits<std::int32_t>::max();

// Squares of distances along one line: from those over the axes before, the
// lowest of (x - i)^2 + d[i]. `site`, `value` and `from` have room for n + 1.
void lowest_of(const std::int32_t* d, i64 n, std::int32_t* out, std::int32_t* site, i64* value, std::int32_t* from) {
  // A point with 0 is its own answer, and none past it matters.
  const auto stretch = [&](i64 lo, i64 hi) {
    i64 l = -1;
    for (i64 i = lo; i < hi; ++i) {
      if (d[i] == kNone) continue;
      const i64 height = d[i] + i * i;
      i64 first = lo;
      while (l >= 0) {
        // From where on i is as near as the last site or nearer.
        const i64 gap = 2 * (i - site[l]), over = height - value[l];
        first = over <= 0 ? lo : (over + gap - 1) / gap;
        if (first > from[l]) break;
        first = lo;
        --l;
      }
      if (first >= hi) continue;
      ++l;
      site[l] = static_cast<std::int32_t>(i), value[l] = height, from[l] = static_cast<std::int32_t>(first);
    }
    if (l < 0) {
      std::fill(out + lo, out + hi, kNone);
      return;
    }
    for (i64 k = 0; k <= l; ++k) {
      const std::int32_t s = site[k], base = static_cast<std::int32_t>(value[k] - static_cast<i64>(s) * s);
      const std::int32_t end = k < l ? from[k + 1] : static_cast<std::int32_t>(hi);
      for (std::int32_t x = from[k]; x < end; ++x) out[x] = (x - s) * (x - s) + base;
    }
  };
  i64 at = 0;
  while (at < n) {
    if (d[at] == 0) {
      out[at++] = 0;
      continue;
    }
    i64 end = at;
    while (end < n && d[end] != 0) ++end;
    stretch(std::max<i64>(at - 1, 0), std::min(end + 1, n));
    at = end;
  }
}

TURBO_CLONES void steps_down(const Bytes* row, const std::int32_t* before, i64 n, std::int32_t* to) {
  for (i64 i = 0; i < n; ++i) {
    const std::int32_t far = before[i] == kNone ? kNone : before[i] + 1;
    to[i] = row[i] ? far : 0;
  }
}
TURBO_CLONES void steps_up(const std::int32_t* after, i64 n, std::int32_t* to) {
  for (i64 i = 0; i < n; ++i) {
    const std::int32_t far = after[i] == kNone ? kNone : after[i] + 1;
    to[i] = far < to[i] ? far : to[i];
  }
}
TURBO_CLONES void squares(std::int32_t* x, i64 n) {
  for (i64 i = 0; i < n; ++i) x[i] = x[i] == kNone ? kNone : x[i] * (x[i] == kNone ? 0 : x[i]);
}
TURBO_CLONES void roots(const std::int32_t* x, i64 n, double* out) {
  for (i64 i = 0; i < n; ++i) out[i] = std::sqrt(static_cast<double>(x[i]));
}

// How far each point that is set is from the nearest one that is not. False if
// left undone, also where there is none.
bool far_from_unset(const py::array& x, py::array& out) {
  const auto d = x.ndim();
  if (!is_bool(x) || !is_type<double>(out) || !plain(out) || !out.writeable() || out.ndim() != d) return false;
  double most = 0;
  for (py::ssize_t k = 0; k < d; ++k) {
    if (x.shape(k) != out.shape(k)) return false;
    most += static_cast<double>(x.shape(k)) * static_cast<double>(x.shape(k));
  }
  if (most > 1e9) return false;
  const auto* from = static_cast<const Bytes*>(x.data());
  auto* to = static_cast<double*>(out.mutable_data());
  std::vector<i64> shape(x.shape(), x.shape() + d);
  const i64 size = x.size(), last = shape.back(), rows = size / last;
  const py::gil_scoped_release free;
  std::atomic<bool> unset{false};
  ranges(rows, parts(rows, size, i64{1} << 16), [&](i64 lo, i64 hi) {
    if (!unset && std::memchr(from + lo * last, 0, static_cast<std::size_t>((hi - lo) * last))) unset = true;
  });
  if (!unset) return false;
  const auto held = room<std::int32_t>(size);
  std::int32_t* far = held.get();
  // In steps along the first axis, or along the only one.
  const i64 n = shape[0], across = size / n;
  constexpr i64 kWidth = 1024;
  const i64 blocks = (across + kWidth - 1) / kWidth;
  ranges(blocks, parts(blocks, size), [&](i64 lo, i64 hi) {
    const std::vector<std::int32_t> nothing(kWidth, kNone);
    for (i64 b = lo; b < hi; ++b) {
      const i64 c = b * kWidth, width = std::min(kWidth, across - c);
      for (i64 i = 0; i < n; ++i) steps_down(from + i * across + c, i ? far + (i - 1) * across + c : nothing.data(), width, far + i * across + c);
      for (i64 i = n - 1; i-- > 0;) steps_up(far + (i + 1) * across + c, width, far + i * across + c);
      for (i64 i = 0; i < n; ++i) squares(far + i * across + c, width);
    }
  });
  for (std::size_t axis = 1; axis < shape.size(); ++axis) {
    const i64 length = shape[axis];
    i64 inner = 1;
    for (std::size_t k = axis + 1; k < shape.size(); ++k) inner *= shape[k];
    const i64 lines = size / length;
    ranges(lines, parts(lines, 8 * size), [&](i64 lo, i64 hi) {
      const auto numbers = room<std::int32_t>(4 * (length + 1));
      const auto value = room<i64>(length + 1);
      std::int32_t *line = numbers.get(), *made = line + length + 1, *site = made + length + 1, *start = site + length + 1;
      for (i64 l = lo; l < hi; ++l) {
        std::int32_t* p = far + l / inner * inner * length + l % inner;
        if (inner == 1) copy_numbers(p, length, line);
        else
          for (i64 i = 0; i < length; ++i) line[i] = p[i * inner];
        lowest_of(line, length, made, site, value.get(), start);
        if (axis + 1 == shape.size()) roots(made, length, to + l * length);
        else
          for (i64 i = 0; i < length; ++i) p[i * inner] = made[i];
      }
    });
  }
  if (shape.size() == 1) roots(far, size, to);
  return true;
}

// ---- The nearest point ----------------------------------------------------

// Maurer, Qi and Raghavan (2003), "A linear time algorithm for computing exact
// Euclidean distance transforms of binary images in arbitrary dimensions": one
// line along axis d. near[k * (n + 1) + i] is coordinate k of the point that
// is nearest to place i so far, below 0 for none.
struct Nearest {
  int rank, d;
  i64 n;
  const double* scale;  // of each axis, or null

  double off(const std::int32_t* near, const i64* at, i64 i) const {
    double sum = 0.0;
    for (int k = 0; k < rank; ++k) {
      if (k == d) continue;
      double t = static_cast<double>(near[k * n + i]) - static_cast<double>(at[k]);
      if (scale) t *= scale[k];
      sum += t * t;
    }
    return sum;
  }
  double whole(const std::int32_t* near, const i64* at, i64 i, i64 x) const {
    double sum = 0.0;
    for (int k = 0; k < rank; ++k) {
      double t = static_cast<double>(near[k * n + i] - (k == d ? x : at[k]));
      if (scale) t *= scale[k];
      sum += t * t;
    }
    return sum;
  }
  void operator()(const std::int32_t* near, const i64* at, std::int32_t* out, i64* site, double* away) const {
    i64 l = -1;
    for (i64 i = 0; i < n; ++i) {
      if (near[i] < 0) continue;
      const double place = near[d * n + i], w = off(near, at, i);
      while (l >= 1) {
        const double middle = near[d * n + site[l]];
        double a = middle - near[d * n + site[l - 1]], b = place - middle;
        if (scale) a *= scale[d], b *= scale[d];
        const double c = a + b;
        if (c * away[l] - b * away[l - 1] - a * w - a * b * c <= 0.0) break;
        --l;
      }
      ++l;
      site[l] = i, away[l] = w;
    }
    if (l < 0) {
      std::copy(near, near + rank * n, out);
      return;
    }
    i64 k = 0;
    for (i64 x = 0; x < n; ++x) {
      double best = whole(near, at, site[k], x);
      while (k < l) {
        const double next = whole(near, at, site[k + 1], x);
        if (best <= next) break;
        best = next;
        ++k;
      }
      for (int j = 0; j < rank; ++j) out[j * n + x] = near[j * n + site[k]];
    }
  }
};

// The coordinates of the nearest point that is not set, and maybe the distance.
bool nearest_unset(const py::array& x, const std::vector<double>& scale, py::array& out) {
  const int d = static_cast<int>(x.ndim());
  if (!is_bool(x) || !is_whole<std::int32_t>(out) || !out.writeable() || out.ndim() != d + 1 || out.shape(0) != d) return false;
  for (int k = 0; k < d; ++k)
    if (x.shape(k) != out.shape(k + 1) || x.shape(k) >= (1 << 24)) return false;
  if (!scale.empty() && static_cast<int>(scale.size()) != d) return false;
  const std::vector<i64> shape(x.shape(), x.shape() + d);
  const auto* from = static_cast<const Bytes*>(x.data());
  auto* to = static_cast<std::int32_t*>(out.mutable_data());
  const i64 size = x.size();
  const py::gil_scoped_release free;
  for (int axis = 0; axis < d; ++axis) {
    const i64 n = shape[static_cast<std::size_t>(axis)], lines = size / n;
    i64 inner = 1;
    for (int k = axis + 1; k < d; ++k) inner *= shape[static_cast<std::size_t>(k)];
    const Nearest nearest{d, axis, n, scale.empty() ? nullptr : scale.data()};
    // Lines side by side share their cache lines.
    const i64 group = std::min<i64>(inner, 16), groups = inner == 1 ? lines : size / n / inner * ((inner + group - 1) / group);
    ranges(groups, parts(groups, 32 * size), [&](i64 lo, i64 hi) {
      const auto numbers = room<std::int32_t>(2 * group * d * n);
      const auto site = room<i64>(n + 1);
      const auto away = room<double>(n + 1);
      std::int32_t *near = numbers.get(), *made = near + group * d * n;
      for (i64 g = lo; g < hi; ++g) {
        const i64 across = (inner + group - 1) / group, outer = inner == 1 ? g : g / across, c = inner == 1 ? 0 : g % across * group;
        const i64 many = std::min(group, inner - c), base = outer * n * inner + c;
        if (axis == 0) {
          std::vector<i64> at(static_cast<std::size_t>(d));
          for (i64 l = 0; l < many; ++l) {
            place_of(shape, base + l, at);
            for (i64 i = 0; i < n; ++i) {
              const bool set = from[base + l + i * inner] != 0;
              near[l * d * n + i] = set ? -1 : static_cast<std::int32_t>(i);
              for (int k = 1; k < d; ++k) near[(l * d + k) * n + i] = set ? 0 : static_cast<std::int32_t>(at[static_cast<std::size_t>(k)]);
            }
          }
        } else {
          for (int k = 0; k < d; ++k)
            for (i64 i = 0; i < n; ++i)
              for (i64 l = 0; l < many; ++l) near[(l * d + k) * n + i] = to[k * size + base + l + i * inner];
        }
        std::vector<i64> at(static_cast<std::size_t>(d));
        for (i64 l = 0; l < many; ++l) {
          place_of(shape, base + l, at);
          nearest(near + l * d * n, at.data(), made + l * d * n, site.get(), away.get());
        }
        for (int k = 0; k < d; ++k)
          for (i64 i = 0; i < n; ++i)
            for (i64 l = 0; l < many; ++l) to[k * size + base + l + i * inner] = made[(l * d + k) * n + i];
      }
    });
  }
  return true;
}

// sqrt of the sum over the axes of ((near - place) * scale)^2.
bool distance_to(const py::array& near, const std::vector<double>& scale, py::array& out) {
  const int d = static_cast<int>(out.ndim());
  if (!is_whole<std::int32_t>(near) || near.ndim() != d + 1 || near.size() != d * out.size() || !is_type<double>(out) || !plain(out) || !out.writeable()) return false;
  const std::vector<i64> shape(out.shape(), out.shape() + d);
  const auto* from = static_cast<const std::int32_t*>(near.data());
  auto* to = static_cast<double*>(out.mutable_data());
  const i64 size = out.size(), n = shape.back(), rows = size / n;
  const py::gil_scoped_release free;
  ranges(rows, parts(rows, d * size), [&](i64 lo, i64 hi) {
    std::vector<i64> at(static_cast<std::size_t>(d));
    for (i64 r = lo; r < hi; ++r) {
      place_of(shape, r * n, at);
      double* row = to + r * n;
      for (int k = 0; k < d; ++k) {
        const std::int32_t* p = from + k * size + r * n;
        const double s = scale.empty() ? 1.0 : scale[static_cast<std::size_t>(k)];
        const auto start = static_cast<std::int32_t>(at[static_cast<std::size_t>(k)]), step = static_cast<std::int32_t>(k == d - 1);
        for (i64 i = 0; i < n; ++i) {
          const double t = static_cast<double>(p[i] - (start + step * static_cast<std::int32_t>(i))) * s;
          row[i] = k ? row[i] + t * t : t * t;
        }
      }
      for (i64 i = 0; i < n; ++i) row[i] = std::sqrt(row[i]);
    }
  });
  return true;
}

// ---- Sums over regions ----------------------------------------------------

template <class L>
bool range_of(const L* labels, i64 size, i64* low, i64* high) {
  std::atomic<i64> least{std::numeric_limits<i64>::max()}, most{std::numeric_limits<i64>::min()};
  ranges(size, parts(size, size, i64{1} << 16), [&](i64 lo, i64 hi) {
    L a = labels[lo], b = labels[lo];
    for (i64 i = lo; i < hi; ++i) a = std::min(a, labels[i]), b = std::max(b, labels[i]);
    for (i64 seen = least; a < seen && !least.compare_exchange_weak(seen, a);) {}
    for (i64 seen = most; b > seen && !most.compare_exchange_weak(seen, b);) {}
  });
  *low = least, *high = most;
  return *low >= 0 && *high <= size;
}

// How many points each region has, their sum, and with `moments` the sums of
// each point times its place along every axis. Region 0 only if `all`.
template <class T, class L>
void add_up(const T* x, const L* labels, const std::vector<i64>& shape, bool all, int moments, i64 many, i64* counts, double* sums) {
  const i64 n = shape.back();
  i64 rows = 1;
  for (std::size_t k = 0; k + 1 < shape.size(); ++k) rows *= shape[k];
  std::vector<i64> at(shape.size());
  const int d = static_cast<int>(shape.size());
  for (i64 r = 0; r < rows; ++r) {
    if (moments) place_of(shape, r * n, at);
    const L* mine = labels + r * n;
    const T* row = x + r * n;
    for (i64 i = 0; i < n;) {
      const L label = mine[i];
      if (label == 0 && !all) {
        // Over many at once.
        for (++i; i + 8 <= n; i += 8) {
          L any = 0;
          for (int k = 0; k < 8; ++k) any |= mine[i + k];
          if (any) break;
        }
        while (i < n && mine[i] == 0) ++i;
        continue;
      }
      i64 end = i;
      double sum = sums[label];
      if (!moments) {
        for (; end < n && mine[end] == label; ++end) sum += static_cast<double>(row[end]);
      } else {
        double part[8];
        for (int k = 0; k < d; ++k) part[k] = sums[(k + 1) * many + label];
        for (; end < n && mine[end] == label; ++end) {
          const auto v = static_cast<double>(row[end]);
          sum += v;
          for (int k = 0; k + 1 < d; ++k) part[k] += v * static_cast<double>(at[static_cast<std::size_t>(k)]);
          part[d - 1] += v * static_cast<double>(end);
        }
        for (int k = 0; k < d; ++k) sums[(k + 1) * many + label] = part[k];
      }
      sums[label] = sum;
      counts[label] += end - i;
      i = end;
    }
  }
}

// Whether numpy has nothing to say when it multiplies them by their places.
template <class T>
bool quiet(const T* x, i64 size) {
  if constexpr (!std::is_floating_point_v<T>) return true;
  std::atomic<bool> odd{false};
  ranges(size, parts(size, size, i64{1} << 16), [&](i64 lo, i64 hi) {
    bool good = true;
    for (i64 i = lo; i < hi; ++i) good &= std::abs(static_cast<double>(x[i])) < 1e290;
    if (!good) odd = true;
  });
  return !odd;
}

template <class F>
bool with_kind(const py::array& x, F&& f) {
  if (x.dtype().byteorder() == '>' || !plain(x)) return false;
  switch (x.dtype().char_()) {
    case '?': return f(static_cast<const Bytes*>(nullptr));
    case 'b': return f(static_cast<const std::int8_t*>(nullptr));
    case 'B': return f(static_cast<const std::uint8_t*>(nullptr));
    case 'h': return f(static_cast<const std::int16_t*>(nullptr));
    case 'H': return f(static_cast<const std::uint16_t*>(nullptr));
    case 'i': return f(static_cast<const std::int32_t*>(nullptr));
    case 'I': return f(static_cast<const std::uint32_t*>(nullptr));
    case 'f': return f(static_cast<const float*>(nullptr));
    case 'd': return f(static_cast<const double*>(nullptr));
    default:
      if (x.itemsize() == 8 && x.dtype().kind() == 'i') return f(static_cast<const std::int64_t*>(nullptr));
      return false;
  }
}

// (counts, sums) for the labels from 0 to the highest, or None if left undone.
py::object label_sums(const py::array& x, const py::array& labels, bool all, bool moments) {
  const auto d = x.ndim();
  if (d < 1 || d > 7 || labels.ndim() != d || !std::equal(x.shape(), x.shape() + d, labels.shape())) return py::none();
  const std::vector<i64> shape(x.shape(), x.shape() + d);
  const auto work = [&](const auto* labels_) -> py::object {
    using L = std::remove_cv_t<std::remove_pointer_t<decltype(labels_)>>;
    const auto* l = static_cast<const L*>(labels.data());
    i64 low = 0, high = 0;
    bool right;
    {
      const py::gil_scoped_release free;
      right = range_of(l, x.size(), &low, &high);
    }
    if (!right) return py::none();
    const i64 many = high + 1, kinds = moments ? d + 1 : 1;
    py::array_t<i64> counts(many);
    py::array_t<double> sums({kinds, many});
    std::fill_n(counts.mutable_data(), many, 0);
    std::fill_n(sums.mutable_data(), many * kinds, 0.0);
    i64* c = counts.mutable_data();
    double* s = sums.mutable_data();
    const bool done = with_kind(x, [&](const auto* kind) {
      using T = std::remove_cv_t<std::remove_pointer_t<decltype(kind)>>;
      const auto* p = static_cast<const T*>(x.data());
      const py::gil_scoped_release free;
      if (moments && !quiet(p, x.size())) return false;
      add_up(p, l, shape, all, moments, many, c, s);
      return true;
    });
    if (!done) return py::none();
    return py::make_tuple(counts, sums);
  };
  if (is_whole<std::int32_t>(labels)) return work(static_cast<const std::int32_t*>(nullptr));
  if (is_whole<i64>(labels)) return work(static_cast<const i64*>(nullptr));
  return py::none();
}

// ---- Boxes -----------------------------------------------------------------

struct Span {
  i64 first = std::numeric_limits<i64>::max(), last = -1;
  void take(i64 from, i64 to) { first = std::min(first, from), last = std::max(last, to); }
};

// The spans of the labels from 1 to `most` along each axis, in the rows lo ... hi.
template <class L>
void spans_of(const L* labels, const std::vector<i64>& shape, i64 most, i64 lo, i64 hi, Span* spans) {
  const std::size_t d = shape.size();
  const i64 n = shape.back();
  std::vector<i64> place(d);
  for (i64 r = lo; r < hi; ++r) {
    const L* row = labels + r * n;
    place_of(shape, r * n, place);
    for (i64 j = 0; j < n;) {
      if (j + 8 <= n) {
        L any = 0;
        for (i64 k = 0; k < 8; ++k) any |= row[j + k];
        if (!any) {
          j += 8;
          continue;
        }
      }
      const L v = row[j];
      const i64 from = j;
      while (++j < n && row[j] == v) {}
      if (v < 1 || v > most) continue;
      Span* own = spans + (static_cast<i64>(v) - 1) * static_cast<i64>(d);
      for (std::size_t k = 0; k + 1 < d; ++k) own[k].take(place[k], place[k]);
      own[d - 1].take(from, j - 1);
    }
  }
}

// The slices around each label from 1 to `most`, None for one that is not there.
// None for all if left undone.
py::object boxes(const py::array& labels, i64 most) {
  const i64 d = labels.ndim(), size = labels.size();
  if (d < 1 || d > 7 || most < 1 || most > size) return py::none();
  const std::vector<i64> shape(labels.shape(), labels.shape() + d);
  std::vector<Span> spans(static_cast<std::size_t>(most * d));
  const auto work = [&](const auto* l) {
    const py::gil_scoped_release free;
    const i64 rows = size / shape.back(), count = std::clamp<i64>(size / (8 * most * d), 1, parts(rows, size, i64{1} << 16));
    std::vector<std::vector<Span>> others(static_cast<std::size_t>(count - 1));
    parallel(count, [&](i64 t) {
      Span* own = spans.data();
      if (t) {
        auto& mine = others[static_cast<std::size_t>(t - 1)];
        mine.resize(spans.size());
        own = mine.data();
      }
      spans_of(l, shape, most, rows * t / count, rows * (t + 1) / count, own);
    });
    for (const auto& mine : others)
      for (std::size_t k = 0; k < spans.size(); ++k) spans[k].take(mine[k].first, mine[k].last);
  };
  if (is_whole<std::int32_t>(labels)) work(static_cast<const std::int32_t*>(labels.data()));
  else if (is_whole<i64>(labels)) work(static_cast<const i64*>(labels.data()));
  else return py::none();
  py::list made(static_cast<std::size_t>(most));
  for (i64 v = 0; v < most; ++v) {
    const Span* own = spans.data() + v * d;
    if (own->last < 0) {
      made[static_cast<std::size_t>(v)] = py::none();
      continue;
    }
    py::tuple box(static_cast<std::size_t>(d));
    for (i64 k = 0; k < d; ++k) {
      const py::int_ from(own[k].first), to(own[k].last + 1);
      box[static_cast<std::size_t>(k)] = py::reinterpret_steal<py::object>(PySlice_New(from.ptr(), to.ptr(), nullptr));
    }
    made[static_cast<std::size_t>(v)] = box;
  }
  return made;
}

}  // namespace

void add_regions(py::module_& m) {
  m.def("label", &label);
  m.def("fill_regions", &fill_regions);
  m.def("far_from_unset", &far_from_unset);
  m.def("nearest_unset", &nearest_unset);
  m.def("distance_to", &distance_to);
  m.def("label_sums", &label_sums);
  m.def("boxes", &boxes);
}

}  // namespace turbosci
