// Sparse matrices by rows: the functions of scipy.sparse._sparsetools on
// threads, each number from the same terms in the same order. A function
// returns false, or -1, where scipy is to do the work.
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "held.h"
#include "lines.h"

namespace turbosci {
namespace {

using std::size_t;

template <class T>
bool has_type(const py::array& x) {
  const char kind = x.dtype().kind();
  return kind == (std::is_floating_point_v<T> ? 'f' : 'i') && x.itemsize() == sizeof(T) && x.dtype().byteorder() != '>' && x.ndim() == 1 &&
         (x.flags() & py::array::c_style) && (x.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_);
}
template <class T>
const T* from(const py::array& x) {
  return static_cast<const T*>(x.data());
}
template <class T>
T* onto(py::array& x) {
  return static_cast<T*>(x.mutable_data());
}

// f(I{}, T{}) for the types of the index arrays and the values.
template <class F>
auto by_type(const py::array& index, const py::array& value, F&& f) {
  using i32 = std::int32_t;
  const bool wide = has_type<i64>(index), narrow = has_type<i32>(index);
  if (!wide && !narrow) return decltype(f(i32{}, double{})){};
  if (has_type<double>(value)) return narrow ? f(i32{}, double{}) : f(i64{}, double{});
  if (has_type<float>(value)) return narrow ? f(i32{}, float{}) : f(i64{}, float{});
  return decltype(f(i32{}, double{})){};
}

// Rows lo ... hi of `count` parts with about as many numbers each.
template <class I>
std::vector<i64> cuts(const I* start, i64 rows, i64 count) {
  std::vector<i64> at(static_cast<size_t>(count + 1));
  const i64 base = start[0], all = start[rows] - base;
  for (i64 k = 0; k <= count; ++k) at[static_cast<size_t>(k)] = k == count ? rows : std::lower_bound(start, start + rows, static_cast<I>(base + all * k / count)) - start;
  at[0] = 0;
  return at;
}

// Whether the arrays of a matrix by rows are what they should be.
template <class I>
bool is_matrix(const py::array& start, const py::array& index, i64 rows) {
  if (!has_type<I>(start) || !has_type<I>(index) || rows < 0 || start.size() != rows + 1) return false;
  const I* p = from<I>(start);
  return p[0] == 0 && p[rows] >= 0 && p[rows] <= index.size();
}
template <class I>
bool ascends(const I* start, i64 rows) {
  i64 bad = 0;
  for (i64 i = 0; i < rows; ++i) bad |= start[i] > start[i + 1];
  return !bad;
}
// Whether all of n indices are at least 0 and below `limit`.
template <class I>
bool are_within(const I* index, i64 n, i64 limit) {
  std::atomic<bool> good{true};
  ranges(n, parts(n, n, i64{1} << 16), [&](i64 lo, i64 hi) {
    using U = std::make_unsigned_t<I>;
    U most = 0;
    for (i64 k = lo; k < hi; ++k) most = std::max(most, static_cast<U>(index[k]));
    if (static_cast<std::uint64_t>(most) >= static_cast<std::uint64_t>(limit)) good = false;
  });
  return good || n == 0;
}

template <class I, class T>
TURBO_INLINE void rows_times(const I* start, const I* index, const T* value, const T* x, T* y, i64 lo, i64 hi) {
  for (i64 i = lo; i < hi; ++i) {
    T sum = y[i];
    for (I k = start[i]; k < start[i + 1]; ++k) sum += value[k] * x[index[k]];
    y[i] = sum;
  }
}

constexpr i64 kGrain = i64{1} << 13;  // numbers worth a thread

template <class I, class T>
void multiply(const I* start, const I* index, const T* value, const T* x, T* y, i64 rows) {
  const i64 count = parts(rows, start[rows], kGrain);
  if (count < 2) return rows_times(start, index, value, x, y, 0, rows);
  const auto at = cuts(start, rows, count);
  parallel(count, [&](i64 t) { rows_times(start, index, value, x, y, at[static_cast<size_t>(t)], at[static_cast<size_t>(t + 1)]); });
}

// y += A x, A by rows.
bool csr_times(i64 rows, i64 columns, const py::array& start, const py::array& index, const py::array& value, const py::array& x, py::array& y) {
  return by_type(index, value, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!is_matrix<I>(start, index, rows) || !has_type<T>(x) || !has_type<T>(y) || !y.writeable() || x.size() != columns || y.size() != rows) return false;
    const I *p = from<I>(start), *j = from<I>(index);
    if (value.size() < p[rows]) return false;
    const T *a = from<T>(value), *in = from<T>(x);
    T* out = onto<T>(y);
    const py::gil_scoped_release free;
    multiply(p, j, a, in, out, rows);
    return true;
  });
}

// The same for `many` vectors side by side.
bool csr_times_many(i64 rows, i64 columns, i64 many, const py::array& start, const py::array& index, const py::array& value, const py::array& x, py::array& y) {
  return by_type(index, value, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!is_matrix<I>(start, index, rows) || !has_type<T>(x) || !has_type<T>(y) || !y.writeable() || x.size() != columns * many || y.size() != rows * many) return false;
    const I *p = from<I>(start), *j = from<I>(index);
    const i64 count = parts(rows, i64{p[rows]} * many, kGrain);
    if (count < 2 || value.size() < p[rows] || !ascends(p, rows)) return false;
    const T *a = from<T>(value), *in = from<T>(x);
    T* out = onto<T>(y);
    const py::gil_scoped_release free;
    const auto at = cuts(p, rows, count);
    parallel(count, [&](i64 t) {
      for (i64 r = at[static_cast<size_t>(t)]; r < at[static_cast<size_t>(t + 1)]; ++r) {
        T* to = out + r * many;
        for (I k = p[r]; k < p[r + 1]; ++k) {
          const T factor = a[k], *b = in + static_cast<i64>(j[k]) * many;
          for (i64 c = 0; c < many; ++c) to[c] += factor * b[c];
        }
      }
    });
    return true;
  });
}

// y += A x, A by columns: the products go to a few bins of rows first, each
// thread's own, and are summed up bin by bin in the order of the columns.
bool csc_times(i64 rows, i64 columns, const py::array& start, const py::array& index, const py::array& value, const py::array& x, py::array& y) {
  return by_type(index, value, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!is_matrix<I>(start, index, columns) || !has_type<T>(x) || !has_type<T>(y) || !y.writeable() || x.size() != columns || y.size() != rows) return false;
    const I *p = from<I>(start), *row = from<I>(index);
    const T *a = from<T>(value), *in = from<T>(x);
    const i64 all = p[columns], count = std::min<i64>(parts(columns, all, kGrain), 2 * api().threads());
    if (value.size() < all || count < 3) return false;
    T* out = onto<T>(y);
    const py::gil_scoped_release free;
    int shift = 0;
    while ((rows - 1) >> shift >= 64) ++shift;
    const i64 bins = ((rows - 1) >> shift) + 1;
    const Held held(all + (all * static_cast<i64>(sizeof(I)) + 7) / 8);
    T* product = reinterpret_cast<T*>(held.get());
    I* place = reinterpret_cast<I*>(held.get() + all);
    const auto at = cuts(p, columns, count);
    std::vector<i64> begin(static_cast<size_t>(count * (bins + 1)));
    parallel(count, [&](i64 t) {
      const i64 lo = at[static_cast<size_t>(t)], hi = at[static_cast<size_t>(t + 1)];
      i64* mine = begin.data() + t * (bins + 1);
      i64 next[65] = {};
      for (I k = p[lo]; k < p[hi]; ++k) ++next[row[k] >> shift];
      i64 sum = p[lo];
      for (i64 b = 0; b < bins; ++b) mine[b] = sum, sum += next[b], next[b] = mine[b];
      mine[bins] = sum;
      for (i64 c = lo; c < hi; ++c) {
        const T factor = in[c];
        for (I k = p[c]; k < p[c + 1]; ++k) {
          const i64 to = next[row[k] >> shift]++;
          place[to] = row[k];
          product[to] = a[k] * factor;
        }
      }
    });
    parallel(bins, [&](i64 b) {
      for (i64 t = 0; t < count; ++t) {
        const i64* mine = begin.data() + t * (bins + 1);
        for (i64 k = mine[b]; k < mine[b + 1]; ++k) out[place[k]] += product[k];
      }
    });
    return true;
  });
}

// Numbers sorted by their row (or column) without a change of their order: how
// many of n go to each of `rows` places, then where. row(k) says to which,
// number k goes, put(k, to) takes it there. K parts of the n numbers have
// counts of their own.
template <class I, class Bounds, class Each>
void scatter(i64 rows, i64 count, const Bounds& bounds, const Each& each, I* start, i64 all) {
  std::vector<I> tables(static_cast<size_t>(count * rows));
  parallel(count, [&](i64 t) {
    I* mine = tables.data() + t * rows;
    each(bounds(t), bounds(t + 1), [&](i64, i64 row, i64) TURBO_LAMBDA { ++mine[row]; });
  });
  const i64 blocks = std::max<i64>(1, std::min<i64>(count, rows / 1024));
  std::vector<i64> sums(static_cast<size_t>(blocks + 1));
  parallel(blocks, [&](i64 b) {
    i64 sum = 0;
    for (i64 t = 0; t < count; ++t)
      for (i64 r = rows * b / blocks; r < rows * (b + 1) / blocks; ++r) sum += tables[static_cast<size_t>(t * rows + r)];
    sums[static_cast<size_t>(b + 1)] = sum;
  });
  for (i64 b = 0; b < blocks; ++b) sums[static_cast<size_t>(b + 1)] += sums[static_cast<size_t>(b)];
  parallel(blocks, [&](i64 b) {
    I sum = static_cast<I>(sums[static_cast<size_t>(b)]);
    for (i64 r = rows * b / blocks; r < rows * (b + 1) / blocks; ++r) {
      start[r] = sum;
      for (i64 t = 0; t < count; ++t) {
        I& here = tables[static_cast<size_t>(t * rows + r)];
        const I many = here;
        here = sum, sum = static_cast<I>(sum + many);
      }
    }
  });
  start[rows] = static_cast<I>(all);
  parallel(count, [&](i64 t) {
    I* next = tables.data() + t * rows;
    each(bounds(t), bounds(t + 1), [&](i64 k, i64 row, i64 line) TURBO_LAMBDA { each.put(next[row]++, k, line); });
  });
}

template <class I, class T>
struct RowsOf {  // the numbers of a matrix by rows, to be sorted by columns
  const I *start, *index;
  const T* value;
  I* to_index;
  T* to_value;
  template <class F>
  TURBO_INLINE void operator()(i64 lo, i64 hi, F&& f) const {
    for (i64 i = lo; i < hi; ++i)
      for (I k = start[i]; k < start[i + 1]; ++k) f(k, index[k], i);
  }
  TURBO_INLINE void put(I to, i64 k, i64 line) const {
    to_index[to] = static_cast<I>(line);
    to_value[to] = value[k];
  }
};
template <class I, class T>
struct Places {  // numbers with their rows and columns, to be sorted by rows
  const I *row, *column;
  const T* value;
  I* to_index;
  T* to_value;
  template <class F>
  TURBO_INLINE void operator()(i64 lo, i64 hi, F&& f) const {
    for (i64 k = lo; k < hi; ++k) f(k, row[k], 0);
  }
  TURBO_INLINE void put(I to, i64 k, i64) const {
    to_index[to] = column[k];
    to_value[to] = value[k];
  }
};

// How many parts are worth a table of `rows` counts each.
i64 tables_for(i64 rows, i64 n) { return std::min<i64>({i64{api().threads()}, n / (i64{1} << 14), 4 * n / std::max<i64>(rows, 1)}); }

bool csr_turned(i64 rows, i64 columns, const py::array& start, const py::array& index, const py::array& value, py::array& out_start, py::array& out_index, py::array& out_value) {
  return by_type(index, value, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!is_matrix<I>(start, index, rows) || !has_type<I>(out_start) || !has_type<I>(out_index) || !has_type<T>(out_value)) return false;
    const I *p = from<I>(start), *j = from<I>(index);
    const i64 n = p[rows], count = tables_for(columns, n);
    if (count < 2 || value.size() < n || out_start.size() != columns + 1 || out_index.size() < n || out_value.size() < n) return false;
    const RowsOf<I, T> each{p, j, from<T>(value), onto<I>(out_index), onto<T>(out_value)};
    I* to = onto<I>(out_start);
    const py::gil_scoped_release free;
    if (!ascends(p, rows) || !are_within(j, n, columns)) return false;
    const auto at = cuts(p, rows, count);
    scatter<I>(columns, count, [&](i64 t) { return at[static_cast<size_t>(t)]; }, each, to, n);
    return true;
  });
}

bool coo_by_rows(i64 rows, i64, i64 n, const py::array& row, const py::array& column, const py::array& value, py::array& out_start, py::array& out_index, py::array& out_value) {
  return by_type(row, value, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!has_type<I>(column) || !has_type<I>(out_start) || !has_type<I>(out_index) || !has_type<T>(out_value)) return false;
    const i64 count = tables_for(rows, n);
    if (count < 2 || std::min({row.size(), column.size(), value.size(), out_index.size(), out_value.size()}) < n || out_start.size() != rows + 1) return false;
    const Places<I, T> each{from<I>(row), from<I>(column), from<T>(value), onto<I>(out_index), onto<T>(out_value)};
    I* to = onto<I>(out_start);
    const py::gil_scoped_release free;
    if (!are_within(each.row, n, rows)) return false;
    scatter<I>(rows, count, [&](i64 t) { return n * t / count; }, each, to, n);
    return true;
  });
}

// ---- Products of two sparse matrices ---------------------------------------

struct Counted {  // what `product_size` found last, for the product after it
  const void *a = nullptr, *b = nullptr;
  i64 rows = 0;
  std::vector<i64> start;
};
thread_local Counted t_counted;

// Rows of A cut so that the products are shared evenly.
template <class I>
std::vector<i64> product_cuts(const I* ap, const I* aj, const I* bp, i64 rows, i64& work) {
  std::vector<i64> sum(static_cast<size_t>(rows + 1));
  const i64 many = parts(rows, ap[rows], i64{1} << 14);
  ranges(rows, many, [&](i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      i64 one = 1;
      for (I k = ap[i]; k < ap[i + 1]; ++k) one += bp[aj[k] + 1] - bp[aj[k]];
      sum[static_cast<size_t>(i + 1)] = one;
    }
  });
  for (i64 i = 0; i < rows; ++i) sum[static_cast<size_t>(i + 1)] += sum[static_cast<size_t>(i)];
  work = sum.back();
  return cuts(sum.data(), rows, parts(rows, work, i64{1} << 13));
}

i64 product_size(i64 rows, i64 columns, const py::array& ap, const py::array& aj, const py::array& bp, const py::array& bj) {
  const auto run = [&](auto i) -> i64 {
    using I = decltype(i);
    if (!is_matrix<I>(ap, aj, rows) || !has_type<I>(bp) || !has_type<I>(bj) || bp.size() < 1 || !is_matrix<I>(bp, bj, bp.size() - 1)) return -1;
    const I *a = from<I>(ap), *j = from<I>(aj), *b = from<I>(bp), *k = from<I>(bj);
    const i64 inner = bp.size() - 1;
    const py::gil_scoped_release free;
    if (!ascends(a, rows) || !ascends(b, inner) || !are_within(j, a[rows], inner) || !are_within(k, b[inner], columns)) return -1;
    i64 work = 0;
    const auto at = product_cuts(a, j, b, rows, work);
    auto& start = t_counted.start;
    start.assign(static_cast<size_t>(rows + 1), 0);
    i64* counts = start.data();
    parallel(static_cast<i64>(at.size()) - 1, [&](i64 t) {
      std::vector<I> seen(static_cast<size_t>(columns), static_cast<I>(-1));
      for (i64 row = at[static_cast<size_t>(t)]; row < at[static_cast<size_t>(t + 1)]; ++row) {
        i64 found = 0;
        for (I x = a[row]; x < a[row + 1]; ++x)
          for (I y = b[j[x]]; y < b[j[x] + 1]; ++y)
            if (seen[static_cast<size_t>(k[y])] != static_cast<I>(row)) seen[static_cast<size_t>(k[y])] = static_cast<I>(row), ++found;
        counts[row + 1] = found;
      }
    });
    for (i64 row = 0; row < rows; ++row) start[static_cast<size_t>(row + 1)] += start[static_cast<size_t>(row)];
    t_counted.a = a, t_counted.b = k, t_counted.rows = rows;
    return start.back();
  };
  t_counted.a = nullptr;
  return has_type<std::int32_t>(ap) ? run(std::int32_t{}) : has_type<i64>(ap) ? run(i64{}) : -1;
}

bool product(i64 rows, i64 columns, const py::array& ap, const py::array& aj, const py::array& ax, const py::array& bp, const py::array& bj, const py::array& bx, py::array& cp, py::array& cj, py::array& cx) {
  return by_type(aj, ax, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!is_matrix<I>(ap, aj, rows) || !has_type<I>(bp) || !has_type<I>(bj) || !has_type<T>(bx) || !has_type<I>(cp) || !has_type<I>(cj) || !has_type<T>(cx)) return false;
    const I *a = from<I>(ap), *j = from<I>(aj), *b = from<I>(bp), *k = from<I>(bj);
    const T *x = from<T>(ax), *y = from<T>(bx);
    // scipy asks for the size first; its rows say where each thread writes.
    if (t_counted.a != a || t_counted.b != k || t_counted.rows != rows) return false;
    t_counted.a = nullptr;
    const std::vector<i64> start = std::move(t_counted.start);
    const i64 inner = bp.size() - 1, all = start.back();
    if (!is_matrix<I>(bp, bj, inner) || cp.size() != rows + 1 || cj.size() < all || cx.size() < all || ax.size() < a[rows] || bx.size() < b[inner]) return false;
    I *to_start = onto<I>(cp), *to_index = onto<I>(cj);
    T* to_value = onto<T>(cx);
    const py::gil_scoped_release free;
    if (!are_within(j, a[rows], inner) || !are_within(k, b[inner], columns)) return false;
    i64 work = 0;
    const auto at = product_cuts(a, j, b, rows, work);
    std::vector<i64> kept(static_cast<size_t>(rows));
    std::atomic<bool> good{true};
    parallel(static_cast<i64>(at.size()) - 1, [&](i64 t) {
      std::vector<I> next(static_cast<size_t>(columns), static_cast<I>(-1));
      std::vector<T> sums(static_cast<size_t>(columns), T{0});
      I* const follow = next.data();
      T* const sum = sums.data();
      for (i64 row = at[static_cast<size_t>(t)]; row < at[static_cast<size_t>(t + 1)]; ++row) {
        I head = -2;
        i64 length = 0;
        for (I m = a[row]; m < a[row + 1]; ++m) {
          const T factor = x[m];
          for (I l = b[j[m]]; l < b[j[m] + 1]; ++l) {
            const I c = k[l];
            sum[c] += factor * y[l];
            if (follow[c] == -1) follow[c] = head, head = c, ++length;
          }
        }
        i64 to = start[static_cast<size_t>(row)];
        if (length > start[static_cast<size_t>(row + 1)] - to) {
          good = false;
          return;
        }
        for (i64 l = 0; l < length; ++l) {
          if (sum[head] != 0) to_index[to] = head, to_value[to] = sum[head], ++to;
          const I last = head;
          head = follow[head];
          follow[last] = -1, sum[last] = 0;
        }
        kept[static_cast<size_t>(row)] = to - start[static_cast<size_t>(row)];
      }
    });
    if (!good) return false;
    // Sums of 0 are left out.
    i64 end = 0;
    for (i64 row = 0; row < rows; ++row) {
      const i64 was = start[static_cast<size_t>(row)], many = kept[static_cast<size_t>(row)];
      to_start[row] = static_cast<I>(end);
      if (was != end && many) {
        std::memmove(to_index + end, to_index + was, static_cast<size_t>(many) * sizeof(I));
        std::memmove(to_value + end, to_value + was, static_cast<size_t>(many) * sizeof(T));
      }
      end += many;
    }
    to_start[rows] = static_cast<I>(end);
    return true;
  });
}

// ---- Two matrices number by number -----------------------------------------

template <class I>
bool is_canonical(const I* start, const I* index, i64 rows) {
  std::atomic<bool> good{true};
  ranges(rows, parts(rows, start[rows], i64{1} << 15), [&](i64 lo, i64 hi) {
    for (i64 i = lo; i < hi && good; ++i) {
      i64 bad = start[i] > start[i + 1];
      for (I k = start[i] + 1; k < start[i + 1]; ++k) bad |= !(index[k - 1] < index[k]);
      if (bad) good = false;
    }
  });
  return good;
}

template <class I, class T, class Op, class Take>
TURBO_INLINE void merge(const I* ap, const I* aj, const T* ax, const I* bp, const I* bj, const T* bx, i64 row, const Op& op, Take&& take) {
  I a = ap[row], b = bp[row];
  const I a_end = ap[row + 1], b_end = bp[row + 1];
  while (a < a_end && b < b_end) {
    const I i = aj[a], j = bj[b];
    const T r = op(i <= j ? ax[a] : T{0}, j <= i ? bx[b] : T{0});
    take(std::min(i, j), r);
    a += i <= j, b += j <= i;
  }
  for (; a < a_end; ++a) take(aj[a], op(ax[a], T{0}));
  for (; b < b_end; ++b) take(bj[b], op(T{0}, bx[b]));
}

bool combined(const std::string& name, i64 rows, const py::array& ap, const py::array& aj, const py::array& ax, const py::array& bp, const py::array& bj, const py::array& bx, py::array& cp, py::array& cj, py::array& cx) {
  return by_type(aj, ax, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!is_matrix<I>(ap, aj, rows) || !is_matrix<I>(bp, bj, rows) || !has_type<T>(bx) || !has_type<I>(cp) || !has_type<I>(cj) || !has_type<T>(cx)) return false;
    const I *a = from<I>(ap), *j = from<I>(aj), *b = from<I>(bp), *k = from<I>(bj);
    const T *x = from<T>(ax), *y = from<T>(bx);
    const i64 all = i64{a[rows]} + b[rows], count = parts(rows, all, i64{1} << 14);
    if (count < 2 || ax.size() < a[rows] || bx.size() < b[rows] || cp.size() != rows + 1 || cj.size() < all || cx.size() < all) return false;
    I *to_start = onto<I>(cp), *to_index = onto<I>(cj);
    T* to_value = onto<T>(cx);
    const py::gil_scoped_release free;
    if (!is_canonical(a, j, rows) || !is_canonical(b, k, rows)) return false;
    const auto run = [&](const auto& op) {
      std::vector<i64> begin(static_cast<size_t>(count + 1));
      const auto both = [&](i64 r) { return i64{a[r]} + b[r]; };
      std::vector<i64> at(static_cast<size_t>(count + 1), rows);
      for (i64 t = 0; t < count; ++t) {
        i64 lo = 0, hi = rows;
        while (lo < hi) {
          const i64 middle = (lo + hi) / 2;
          if (both(middle) < all * t / count) lo = middle + 1;
          else hi = middle;
        }
        at[static_cast<size_t>(t)] = t ? lo : 0;
      }
      parallel(count, [&](i64 t) {
        i64 many = 0;
        for (i64 row = at[static_cast<size_t>(t)]; row < at[static_cast<size_t>(t + 1)]; ++row) {
          to_start[row] = static_cast<I>(many);
          merge(a, j, x, b, k, y, row, op, [&](I, T r) TURBO_LAMBDA { many += r != 0; });
        }
        begin[static_cast<size_t>(t + 1)] = many;
      });
      for (i64 t = 0; t < count; ++t) begin[static_cast<size_t>(t + 1)] += begin[static_cast<size_t>(t)];
      parallel(count, [&](i64 t) {
        i64 to = begin[static_cast<size_t>(t)];
        const i64 end = begin[static_cast<size_t>(t + 1)];
        for (i64 row = at[static_cast<size_t>(t)]; row < at[static_cast<size_t>(t + 1)]; ++row) {
          to_start[row] = static_cast<I>(to);
          merge(a, j, x, b, k, y, row, op, [&](I c, T r) TURBO_LAMBDA {
            if (r != 0 && to < end) to_index[to] = c, to_value[to] = r, ++to;
          });
        }
      });
      to_start[rows] = static_cast<I>(begin.back());
    };
    if (name == "plus") run([](T p, T q) TURBO_LAMBDA { return p + q; });
    else if (name == "minus") run([](T p, T q) TURBO_LAMBDA { return p - q; });
    else if (name == "elmul") run([](T p, T q) TURBO_LAMBDA { return p * q; });
    else return false;
    return true;
  });
}

// The indices of every row in order, their values with them. The same sort as
// in scipy, as equal indices may stand in any order.
bool sort_rows(i64 rows, const py::array& start, py::array& index, py::array& value) {
  return by_type(index, value, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!is_matrix<I>(start, index, rows)) return false;
    const I* p = from<I>(start);
    const i64 count = parts(rows, p[rows], i64{1} << 12);
    if (count < 2 || value.size() < p[rows] || !ascends(p, rows)) return false;
    I* j = onto<I>(index);
    T* x = onto<T>(value);
    const py::gil_scoped_release free;
    const auto at = cuts(p, rows, count);
    parallel(count, [&](i64 t) {
      std::vector<std::pair<I, T>> row;
      for (i64 r = at[static_cast<size_t>(t)]; r < at[static_cast<size_t>(t + 1)]; ++r) {
        const I lo = p[r], hi = p[r + 1];
        if (std::is_sorted(j + lo, j + hi) && std::adjacent_find(j + lo, j + hi) == j + hi) continue;
        row.resize(static_cast<size_t>(hi - lo));
        for (I k = lo; k < hi; ++k) row[static_cast<size_t>(k - lo)] = {j[k], x[k]};
        std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (I k = lo; k < hi; ++k) j[k] = row[static_cast<size_t>(k - lo)].first, x[k] = row[static_cast<size_t>(k - lo)].second;
      }
    });
    return true;
  });
}

// out += A, out by rows.
bool to_dense(i64 rows, i64 columns, const py::array& start, const py::array& index, const py::array& value, py::array& out) {
  if (out.ndim() != 2 || out.shape(0) != rows || out.shape(1) != columns || !(out.flags() & py::array::c_style) || !out.writeable() || !(out.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_)) return false;
  return by_type(index, value, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if (!is_matrix<I>(start, index, rows) || !is_type<T>(out)) return false;
    const I *p = from<I>(start), *j = from<I>(index);
    const i64 count = parts(rows, p[rows] + rows * columns / 8, i64{1} << 14);
    if (count < 2 || value.size() < p[rows] || !ascends(p, rows)) return false;
    const T* x = from<T>(value);
    T* to = static_cast<T*>(out.mutable_data());
    const py::gil_scoped_release free;
    ranges(rows, count, [&](i64 lo, i64 hi) {
      for (i64 r = lo; r < hi; ++r)
        for (I k = p[r]; k < p[r + 1]; ++k) to[r * columns + j[k]] += x[k];
    });
    return true;
  });
}

// ---- Steps of conjugate gradients ------------------------------------------

using Vector = py::array_t<double, py::array::c_style>;

// p = p * beta + r (or r itself at first), q = A p.
bool cg_direction(const py::array& start, const py::array& index, const Vector& value, const Vector& r, double beta, bool first, Vector& p, Vector& q) {
  const i64 n = r.size();
  if (p.size() != n || q.size() != n) return false;
  const double* from_r = r.data();
  double *to_p = p.mutable_data(), *to_q = q.mutable_data();
  return by_type(index, value, [&](auto i, auto v) {
    using I = decltype(i);
    using T = decltype(v);
    if constexpr (std::is_same_v<T, double>) {
      if (!is_matrix<I>(start, index, n)) return false;
      const I *s = from<I>(start), *j = from<I>(index);
      if (value.size() < s[n]) return false;
      const double* a = value.data();
      const py::gil_scoped_release free;
      ranges(n, parts(n, n, i64{1} << 13), [&](i64 lo, i64 hi) {
        if (first) std::copy(from_r + lo, from_r + hi, to_p + lo);
        else
          for (i64 k = lo; k < hi; ++k) to_p[k] = to_p[k] * beta + from_r[k];
      });
      const i64 count = parts(n, s[n], kGrain);
      const auto at = cuts(s, n, count);
      parallel(count, [&](i64 t) {
        const i64 lo = at[static_cast<size_t>(t)], hi = at[static_cast<size_t>(t + 1)];
        std::fill(to_q + lo, to_q + hi, 0.0);
        rows_times(s, j, a, to_p, to_q, lo, hi);
      });
      return true;
    } else {
      return false;
    }
  });
}

// x += alpha * p, r -= alpha * q.
void cg_move(double alpha, const Vector& p, const Vector& q, Vector& x, Vector& r) {
  const i64 n = p.size();
  if (q.size() != n || x.size() != n || r.size() != n) throw std::invalid_argument("turbosci: unexpected shape");
  const double *from_p = p.data(), *from_q = q.data();
  double *to_x = x.mutable_data(), *to_r = r.mutable_data();
  const py::gil_scoped_release free;
  ranges(n, parts(n, 2 * n, i64{1} << 13), [&](i64 lo, i64 hi) {
    for (i64 k = lo; k < hi; ++k) to_x[k] += alpha * from_p[k];
    for (i64 k = lo; k < hi; ++k) to_r[k] -= alpha * from_q[k];
  });
}

}  // namespace

void add_sparse(py::module_& m) {
  m.def("csr_times", &csr_times);
  m.def("csc_times", &csc_times);
  m.def("csr_times_many", &csr_times_many);
  m.def("csr_turned", &csr_turned);
  m.def("coo_by_rows", &coo_by_rows);
  m.def("product_size", &product_size);
  m.def("sparse_product", &product);
  m.def("sparse_combined", &combined);
  m.def("sort_rows", &sort_rows);
  m.def("to_dense", &to_dense);
  m.def("cg_direction", &cg_direction, py::arg("start"), py::arg("index"), py::arg("value").noconvert(), py::arg("r").noconvert(), py::arg("beta"), py::arg("first"), py::arg("p").noconvert(), py::arg("q").noconvert());
  m.def("cg_move", &cg_move, py::arg("alpha"), py::arg("p").noconvert(), py::arg("q").noconvert(), py::arg("x").noconvert(), py::arg("r").noconvert());
}

}  // namespace turbosci
