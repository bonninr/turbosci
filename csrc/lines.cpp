// Ranks over rows and density estimates, on all cores.
// Each function says whether it did the work; if not, the call is scipy's.
#include "lines.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "image_loops.h"
#include "pool.h"

namespace turbosci {
namespace {

using Array = py::array_t<double, py::array::c_style>;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// The lines of x along an axis as the rows of `out`.
bool lines_apart(const py::array& x, int axis, py::array& out) {
  if (!plain(x) || !plain(out) || !out.writeable() || axis < 0 || axis >= x.ndim() || x.size() != out.size()) return false;
  const Shape s(x, axis);
  const auto work = [&](auto zero) {
    using T = decltype(zero);
    if (!is_type<T>(x) || !is_type<T>(out)) return false;
    const auto* from = static_cast<const T*>(x.data());
    auto* to = static_cast<T*>(out.mutable_data());
    py::gil_scoped_release nogil;
    const i64 blocks = s.blocks();
    ranges(blocks, parts(blocks, x.size()), [&](i64 lo, i64 hi) {
      const auto held = room<double>(s.n * s.together());
      const auto spare = room<T>(s.n * kLanes);
      for (i64 b = lo; b < hi; ++b) {
        read_lines(from, s, b, held.get(), s.n);
        write_rows<T>(held.get(), s.n, s.n, s, b, to, nullptr, spare.get());
      }
    });
    return true;
  };
  return x.itemsize() == 8 ? work(0.0) : work(0.0f);
}

// ---- Ranks -----------------------------------------------------------------

enum class Method { average, min, max, dense, ordinal };

// Sorts rows by their numbers, equal ones as they come and NaN at the end.
template <class T>
class Order {
 public:
  using Key = std::conditional_t<sizeof(T) == 8, u64, u32>;

  explicit Order(i64 n)
      : bits_(n < 200 ? 8 : 11), keys_(room<Key>(n)), sorted_(room<Key>(n)), a_(room<u64>(n)), b_(room<u64>(n)), late_(room<u32>(n)) {}

  // Afterwards index(i) is the place of the number that comes at i, and
  // key(i) is the same for equal numbers. Returns how many are not NaN.
  i64 sort(const T* x, i64 n) {
    Key least = ~Key{0}, most = 0;
    int nans = 0;
    for (i64 i = 0; i < n; ++i) {
      const Key k = key_of(x[i]);
      keys_[i] = k;
      least = std::min(least, k);
      most = std::max(most, k);
      nans |= x[i] != x[i];
    }
    i64 count = n;
    if (nans) {
      count = 0;
      i64 late = 0;
      least = ~Key{0}, most = 0;
      for (i64 i = 0; i < n; ++i) {
        if (x[i] != x[i]) {
          late_[late++] = static_cast<u32>(i);
          continue;
        }
        least = std::min(least, keys_[i]);
        most = std::max(most, keys_[i]);
        a_[count++] = static_cast<u64>(i);
      }
      for (i64 i = 0; i < late; ++i) b_[count + i] = late_[i];
    }
    if (!count) return 0;
    // Two passes over the first bits in which the numbers differ.
    const int width = static_cast<int>(sizeof(Key)) * 8 - std::countl_zero(static_cast<Key>(most - least));
    const int drop = std::max(0, width - 2 * bits_);
    const u64 mask = (u64{1} << bits_) - 1;
    u32 low[2048] = {}, high[2048] = {};
    for (i64 i = 0; i < count; ++i) {
      const u64 index = nans ? a_[i] : static_cast<u64>(i), digits = static_cast<u64>(static_cast<Key>(keys_[index] - least) >> drop);
      a_[i] = digits << 32 | index;
      ++low[digits & mask];
      ++high[digits >> bits_];
    }
    for (u32 k = 0, l = 0, h = 0; k <= mask; ++k) {
      const u32 of_low = low[k], of_high = high[k];
      low[k] = l, high[k] = h;
      l += of_low, h += of_high;
    }
    for (i64 i = 0; i < count; ++i) b_[low[a_[i] >> 32 & mask]++] = a_[i];
    for (i64 i = 0; i < count; ++i) a_[high[b_[i] >> (32 + bits_)]++] = b_[i];
    // The rest of the bits: hardly anything is out of place.
    i64 moves = 0;
    const i64 most_moves = 8 * count;
    for (i64 i = 0; i < count; ++i) {
      const u32 index = static_cast<u32>(a_[i]);
      const Key k = keys_[index];
      i64 j = i;
      for (; j > 0 && sorted_[j - 1] > k; --j) {
        sorted_[j] = sorted_[j - 1];
        b_[j] = b_[j - 1];
      }
      moves += i - j;
      sorted_[j] = k;
      b_[j] = index;
      if (moves > most_moves) return whole(count);
    }
    return count;
  }
  u32 index(i64 i) const { return static_cast<u32>(b_[i]); }
  Key key(i64 i) const { return sorted_[i]; }

 private:
  static Key key_of(T x) {
    x += T{0};  // one zero
    Key k;
    std::memcpy(&k, &x, sizeof k);
    constexpr int kSign = static_cast<int>(sizeof(Key)) * 8 - 1;
    return k ^ (static_cast<Key>(-static_cast<Key>(k >> kSign)) | Key{1} << kSign);
  }

  i64 whole(i64 count) {
    std::vector<std::pair<Key, u32>> all(static_cast<std::size_t>(count));
    for (i64 i = 0; i < count; ++i) all[static_cast<std::size_t>(i)] = {keys_[static_cast<u32>(a_[i])], static_cast<u32>(a_[i])};
    std::sort(all.begin(), all.end());
    for (i64 i = 0; i < count; ++i) sorted_[i] = all[static_cast<std::size_t>(i)].first, b_[i] = all[static_cast<std::size_t>(i)].second;
    return count;
  }

  int bits_;
  std::unique_ptr<Key[]> keys_, sorted_;
  std::unique_ptr<u64[]> a_, b_;
  std::unique_ptr<u32[]> late_;
};

template <class T>
void rank_row(const T* x, i64 n, Method method, Order<T>& order, T* ranks, T* sorted, T* ties) {
  const i64 count = order.sort(x, n);
  if (sorted)
    for (i64 i = 0; i < n; ++i) sorted[i] = x[order.index(i)];
  if (method == Method::ordinal) {
    for (i64 i = 0; i < n; ++i) ranks[order.index(i)] = static_cast<T>(i + 1);
    return;
  }
  T dense = 0;
  for (i64 i = 0; i < n;) {
    i64 end = i + 1;
    if (i < count)
      while (end < count && order.key(end) == order.key(i)) ++end;
    const T equal = static_cast<T>(end - i), first = static_cast<T>(i + 1);
    T rank = first;
    if (method == Method::average) rank = first + (equal - 1) / 2;
    else if (method == Method::max) rank = first + equal - 1;
    else if (method == Method::dense) rank = dense += 1;
    if (ties) ties[i] = equal;
    ranks[order.index(i)] = rank;
    for (i64 k = i + 1; k < end; ++k) {
      ranks[order.index(k)] = rank;
      if (ties) ties[k] = 0;
    }
    i = end;
  }
}

bool rank(const py::array& x, const std::string& method, py::array& ranks, const py::object& sorted, const py::object& ties) {
  const char* names[] = {"average", "min", "max", "dense", "ordinal"};
  int chosen = 0;
  while (chosen < 5 && method != names[chosen]) ++chosen;
  if (chosen == 5 || !plain(x) || !plain(ranks) || x.ndim() < 1 || x.size() != ranks.size()) return false;
  const i64 n = x.shape(x.ndim() - 1), rows = x.size() / n;
  if (n > i64{1} << 22) return false;
  py::array y = sorted.is_none() ? py::array() : sorted.cast<py::array>(), t = ties.is_none() ? py::array() : ties.cast<py::array>();
  const auto work = [&](auto zero) {
    using T = decltype(zero);
    for (const py::array* a : {&x, &static_cast<const py::array&>(ranks)})
      if (!is_type<T>(*a)) return false;
    for (const py::array* a : {&y, &t})
      if (a->size() && (!is_type<T>(*a) || !plain(*a) || a->size() != x.size())) return false;
    const auto* from = static_cast<const T*>(x.data());
    auto* to = static_cast<T*>(ranks.mutable_data());
    T *to_y = y.size() ? static_cast<T*>(y.mutable_data()) : nullptr, *to_t = t.size() ? static_cast<T*>(t.mutable_data()) : nullptr;
    py::gil_scoped_release nogil;
    ranges(rows, parts(rows, x.size() * 8), [&](i64 lo, i64 hi) {
      Order<T> order(n);
      for (i64 r = lo; r < hi; ++r)
        rank_row(from + r * n, n, static_cast<Method>(chosen), order, to + r * n, to_y ? to_y + r * n : nullptr, to_t ? to_t + r * n : nullptr);
    });
    return true;
  };
  return x.itemsize() == 8 ? work(0.0) : work(0.0f);
}

// What rank tests need of each row (or column) of the samples side by side:
// for every sample the sum of its ranks, of equal numbers the mean one, and
// over all runs of t equal numbers the sum of t^3 - t. With `apart` there is
// one sample, ranked by size without its zeros: the sums are those of the
// positive and of the negative numbers, and `counts` says how many there were.
// All of these are whole numbers or halves that a double holds exactly, in
// whatever order they are added up. Returns false if there is a NaN.
bool rank_sums(const std::vector<py::array>& samples, int axis, bool apart, Array& sums, Array& ties, Array& counts) {
  constexpr i64 kLongest = i64{1} << 17;
  if (samples.empty() || (axis != 0 && axis != 1) || (apart && samples.size() != 1)) return false;
  const i64 groups = apart ? 2 : static_cast<i64>(samples.size()), rows = samples[0].ndim() == 2 ? samples[0].shape(1 - axis) : 0;
  std::vector<i64> ends;
  i64 n = 0;
  for (const auto& x : samples) {
    if (x.ndim() != 2 || !is_type<double>(x) || !(x.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_) || x.shape(1 - axis) != rows) return false;
    ends.push_back(n += x.shape(axis));
  }
  if (groups > 255 || n < 1 || n > kLongest || rows < 1 || sums.size() != rows * groups || ties.size() != rows || counts.size() != rows) return false;
  double *to = sums.mutable_data(), *to_ties = ties.mutable_data(), *to_counts = counts.mutable_data();
  std::atomic<bool> nan{false};
  py::gil_scoped_release nogil;
  ranges(rows, parts(rows, rows * n * 8), [&](i64 lo, i64 hi) {
    Order<double> order(n);
    const auto held = room<double>(n);
    const auto group = room<std::uint8_t>(n);
    if (!apart)
      for (i64 g = 0, i = 0; g < groups; ++g)
        for (; i < ends[static_cast<std::size_t>(g)]; ++i) group[i] = static_cast<std::uint8_t>(g);
    std::vector<i64> twice(static_cast<std::size_t>(groups));
    for (i64 r = lo; r < hi && !nan; ++r) {
      i64 m = 0;
      for (const auto& x : samples) {
        const i64 length = x.shape(axis), step = x.strides(axis);
        const char* from = static_cast<const char*>(x.data()) + r * x.strides(1 - axis);
        if (!apart) {
          if (step == sizeof(double)) copy_bytes(held.get() + m, from, static_cast<std::size_t>(length) * sizeof(double));
          else
            for (i64 i = 0; i < length; ++i) held[m + i] = *reinterpret_cast<const double*>(from + i * step);
          m += length;
          continue;
        }
        for (i64 i = 0; i < length; ++i) {
          const double v = *reinterpret_cast<const double*>(from + i * step);
          held[m] = std::fabs(v);
          group[m] = v < 0;
          m += v != 0;
        }
      }
      if (order.sort(held.get(), m) != m) {
        nan = true;
        return;
      }
      std::fill(twice.begin(), twice.end(), 0);
      i64 tied = 0;
      for (i64 i = 0; i < m;) {
        i64 end = i + 1;
        while (end < m && order.key(end) == order.key(i)) ++end;
        const i64 equal = end - i, rank = 2 * i + equal + 1;  // twice the rank
        for (i64 k = i; k < end; ++k) twice[group[order.index(k)]] += rank;
        tied += equal * equal * equal - equal;
        i = end;
      }
      for (i64 g = 0; g < groups; ++g) to[r * groups + g] = static_cast<double>(twice[static_cast<std::size_t>(g)]) / 2;
      to_ties[r] = static_cast<double>(tied);
      to_counts[r] = static_cast<double>(m);
    }
  });
  return !nan;
}

// ---- Density estimates -----------------------------------------------------

// Exponents so low that exp gives 0 take its slow way. They become 0 here, and
// `keep` says 0 for them and 1 for the others. Returns how many others.
TURBO_CLONES i64 without_far(double* part, i64 n, double* keep) {
  i64 near = 0;
  for (i64 j = 0; j < n; ++j) {
    const bool far = part[j] < -745.5;
    keep[j] = far ? 0.0 : 1.0;
    part[j] = far ? 0.0 : part[j];
    near += !far;
  }
  return near;
}
TURBO_CLONES void kept(double* part, const double* keep, i64 n) {
  for (i64 j = 0; j < n; ++j) part[j] *= keep[j];
}

// Sums over the points (n, d) of value * norm * exp(-|point - place|^2 / 2).
void density(const Array& points, const Array& values, const Array& places, double norm, Array& out) {
  constexpr i64 kPlaces = 256;
  if (points.ndim() != 2 || places.ndim() != 2 || points.shape(1) != places.shape(1) || values.size() != points.shape(0) ||
      out.size() != places.shape(0))
    throw std::invalid_argument("turbosci: unexpected shape");
  const i64 n = points.shape(0), d = points.shape(1), size = out.size(), width = std::clamp((size / (2 * api().threads()) + 7) / 8 * 8, i64{32}, kPlaces), blocks = (size + width - 1) / width;
  const double *x = points.data(), *v = values.data(), *at = places.data();
  double* sums = out.mutable_data();
  py::gil_scoped_release nogil;
  ranges(blocks, parts(blocks, size * n), [&](i64 lo, i64 hi) {
    std::vector<double> turned(static_cast<std::size_t>(kPlaces * d));
    alignas(64) double part[kPlaces], keep[kPlaces], sum[kPlaces];
    for (i64 b = lo; b < hi; ++b) {
      const i64 first = b * width, count = std::min(width, size - first);
      for (i64 j = 0; j < count; ++j)
        for (i64 k = 0; k < d; ++k) turned[static_cast<std::size_t>(k * kPlaces + j)] = at[(first + j) * d + k];
      std::fill_n(sum, count, 0.0);
      for (i64 i = 0; i < n; ++i) {
        loops().exponents(x + i * d, turned.data(), d, kPlaces, count, part);
        const i64 near = without_far(part, count, keep);
        // Nothing times a finite number adds nothing.
        if (near == 0 && std::isfinite(v[i]) && std::isfinite(norm)) continue;
        api().exp(part, count, part);
        if (near < count) kept(part, keep, count);
        loops().add_part(part, v[i], norm, count, sum);
      }
      std::copy_n(sum, count, sums + first);
    }
  });
}

}  // namespace

void add_lines(py::module_& m) {
  m.def("stream_from", [](i64 bytes) { return std::exchange(stream_from(), bytes); });
  m.def("lines_apart", &lines_apart);
  m.def("line_rank", &rank);
  m.def("line_rank_sums", &rank_sums, py::arg("samples"), py::arg("axis"), py::arg("apart"), py::arg("sums").noconvert(), py::arg("ties").noconvert(),
        py::arg("counts").noconvert());
  m.def("density", &density, py::arg("points"), py::arg("values"), py::arg("places"), py::arg("norm"), py::arg("out").noconvert());
}

}  // namespace turbosci
