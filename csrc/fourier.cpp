// Fourier transforms of double precision along one axis: many lines, a few side
// by side, or a long one, in parts on all cores. The way of a length into
// factors, the roots of unity and the order of all sums are those of scipy's
// C++ code (ducc by M. Reinecke, see NOTICE), so the bits are the same.
// Lengths with other factors than it has loops for here are left to scipy.
#include "fourier.h"

#include <cmath>
#include <complex>
#include <list>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "held.h"
#include "pairwise.h"
#include "steps.h"

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace turbosci {
namespace {

constexpr i64 kWhole = 10000;  // longer ones are worked on as two shorter ones
constexpr i64 kLongest = i64{1} << 26;
constexpr i64 kShare = i64{1} << 16;  // work, some 15 microseconds of it, for each task

// The n-th roots of unity, as products of two from tables.
class Roots {
 public:
  explicit Roots(i64 n) : n_(n) {
    constexpr long double pi = 3.141592653589793238462643383279502884197L;
    const double angle = static_cast<double>(0.25L * pi / static_cast<long double>(n));
    const i64 wanted = (n + 2) / 2;
    while ((i64{1} << shift_) * (i64{1} << shift_) < wanted) ++shift_;
    const i64 many = i64{1} << shift_;
    fill(low_, many, 1, angle);
    fill(high_, (wanted + many - 1) / many, many, angle);
  }

  i64 count() const { return n_; }
  FourierRoots view() const { return {low_.data(), high_.data(), n_, (i64{1} << shift_) - 1, shift_}; }

  void at(i64 k, double* to) const {
    const bool back = 2 * k > n_;
    if (back) k = n_ - k;
    const double *a = low_.data() + 2 * (k & ((i64{1} << shift_) - 1)), *b = high_.data() + 2 * (k >> shift_);
    const double i = a[0] * b[1] + a[1] * b[0];
    to[0] = a[0] * b[0] - a[1] * b[1];
    to[1] = back ? -i : i;
  }

 private:
  void fill(std::vector<double>& to, i64 count, i64 step, double angle) const {
    to.resize(static_cast<std::size_t>(2 * count));
    to[0] = 1, to[1] = 0;
    for (i64 k = 1; k < count; ++k) {
      // By the eighth of the circle that it is in; k * step <= n / 2.
      i64 x = 8 * k * step;
      const bool left = x >= 2 * n_;
      if (left) x -= 2 * n_;
      const bool past = x >= n_;
      const double part = static_cast<double>(past ? 2 * n_ - x : x) * angle;
      const double c = std::cos(part), s = std::sin(part);
      double* at = to.data() + 2 * k;
      if (!left) at[0] = past ? s : c, at[1] = past ? c : s;
      else at[0] = past ? -c : -s, at[1] = past ? s : c;
      if (2 * k * step == n_) at[1] = -0.0;  // from the half below
    }
  }

  i64 n_, shift_ = 1;
  std::vector<double> low_, high_;
};

std::vector<i64> primes(i64 n) {
  std::vector<i64> found;
  for (i64 d = 2; d * d <= n; ++d)
    for (; n % d == 0; n /= d) found.push_back(d);
  if (n > 1) found.push_back(n);
  return found;
}

// The passes for a length, `whole` false with complex numbers.
struct Passes {
  std::vector<std::vector<double>> roots;
  std::vector<FourierPass> list;

  Passes() = default;
  Passes(i64 n, const Roots& all, bool real) {
    std::vector<i64> factors;
    i64 rest = n;
    if (!real)
      for (; rest % 8 == 0; rest /= 8) factors.push_back(8);
    for (; rest % 4 == 0; rest /= 4) factors.push_back(4);
    if (rest % 2 == 0) {
      rest /= 2;
      factors.push_back(2);
      std::swap(factors.front(), factors.back());
    }
    for (const i64 p : primes(rest)) factors.push_back(p);
    i64 l1 = 1;
    const i64 apart = all.count() / n;
    for (const i64 p : factors) {
      const i64 ido = n / (l1 * p);
      std::vector<double> w;
      if (real) {
        // For each factor the roots of numbers 1, 2 ...
        w.resize(static_cast<std::size_t>((p - 1) * std::max<i64>(ido - 1, 0) + 2));
        for (i64 j = 1; j < p; ++j)
          for (i64 i = 1; i <= (ido - 1) / 2; ++i) all.at(apart * j * l1 * i, w.data() + (j - 1) * (ido - 1) + 2 * i - 2);
      } else {
        w.resize(static_cast<std::size_t>(2 * (p - 1) * (ido - 1)));
        for (i64 i = 1; i < ido; ++i)
          for (i64 j = 1; j < p; ++j) all.at(apart * j * l1 * i, w.data() + 2 * ((j - 1) + (i - 1) * (p - 1)));
      }
      roots.push_back(std::move(w));
      list.push_back({static_cast<int>(p), l1, ido, roots.back().data()});
      l1 *= p;
    }
  }
  int count() const { return static_cast<int>(list.size()); }
};

bool only_factors(i64 n, bool real) {
  for (const i64 p : {2, 3, 5, 7, 11})
    if (!real || p <= 5)
      while (n % p == 0) n /= p;
  return n == 1;
}

// How a transform of n numbers goes, real ones on one side or not.
struct Plan {
  i64 n = 0;
  bool real = false;
  bool halved = false;              // real numbers as n / 2 complex ones
  bool as_table = false;
  i64 inner = 0, one = 0, two = 0;  // the complex length, and its two parts if it is a long one
  std::unique_ptr<Roots> roots, halves;  // of n and of `inner`
  Passes first, second;
  std::vector<double> folds;  // roots for the step between n / 2 and n

  // Whether there is one, for an array of so many axes.
  static bool fits(i64 n, bool real, bool alone) {
    if (n < 2 || n > kLongest) return false;
    if (!real) return only_factors(n, false) && (!apart(n, real, alone) || parts_of(n).second <= kWhole);
    if (halves_it(n, alone)) return only_factors(n / 2, false) && n > 2;
    return only_factors(n, true);
  }
  static bool halves_it(i64 n, bool alone) { return n % 2 == 0 && (n > kWhole || (n > 1000 && ((alone && n % 8 == 0) || !only_factors(n, true)))); }

  // Whether so many lines are worth it: short ones go side by side, and one of
  // them alone takes as long as all that there is room for.
  static bool pays(i64 n, bool real, bool alone, i64 lines) {
    const bool halved = real && halves_it(n, alone);
    return lines > 1 || apart(n, real, alone) || ((halved || !real) && (halved ? n / 2 : n) > kWhole);
  }

  // A long array of complex numbers with no other axes is a table whose rows
  // and columns are transformed as arrays of their own.
  // Whether `segments` below takes them.
  static bool cuts(i64 n, bool alone, i64 lines) {
    return fits(n, true, alone) && (halves_it(n, alone) ? n / 2 : n) <= kWhole && (lines > 1 || !alone);
  }
  static bool apart(i64 n, bool real, bool alone) { return !real && alone && n >= 131072 && parts_of(n).first >= 16; }
  static std::pair<i64, i64> parts_of(i64 n) {
    const auto factors = primes(n);
    i64 a = 1, b = 1;
    for (auto p = factors.rbegin(); p != factors.rend(); ++p) (b > a ? a : b) *= *p;
    return std::minmax(a, b);
  }

  Plan(i64 n_, bool real_, bool alone) : n(n_), real(real_), halved(real_ && halves_it(n_, alone)), inner(halved ? n_ / 2 : n_) {
    roots = std::make_unique<Roots>(n);
    if (halved) halves = std::make_unique<Roots>(inner);
    const Roots& own = halved ? *halves : *roots;
    if (real && !halved) {
      first = Passes(n, own, true);
      return;
    }
    if (apart(n, real, alone)) {
      std::tie(one, two) = parts_of(n);
      first = Passes(one, Roots(one), false);
      second = Passes(two, Roots(two), false);
      as_table = true;
      return;
    }
    if (inner <= kWhole) {
      first = Passes(inner, own, false);
      if (halved) {
        folds.resize(static_cast<std::size_t>(2 * (inner / 2 + 1)));
        for (i64 k = 0; k <= inner / 2; ++k) roots->at(k, folds.data() + 2 * k);
      }
      return;
    }
    auto factors = primes(inner);
    one = two = 1;
    for (auto p = factors.rbegin(); p != factors.rend(); ++p) (one > two ? two : one) *= *p;
    first = Passes(one, own, false);
    second = Passes(two, own, false);
  }
  bool is_long() const { return one > 0; }
};

std::shared_ptr<const Plan> plan_of(i64 n, bool real, bool alone) {
  static std::mutex lock;
  static std::list<std::shared_ptr<const Plan>> last;
  const bool halved = real && Plan::halves_it(n, alone), table = Plan::apart(n, real, alone);
  {
    const std::lock_guard<std::mutex> held(lock);
    for (auto p = last.begin(); p != last.end(); ++p)
      if ((*p)->n == n && (*p)->real == real && (*p)->halved == halved && (*p)->as_table == table) {
        last.splice(last.begin(), last, p);
        return last.front();
      }
  }
  auto made = std::make_shared<const Plan>(n, real, alone);
  const std::lock_guard<std::mutex> held(lock);
  last.push_front(made);
  if (last.size() > 16) last.pop_back();
  return made;
}

constexpr i64 kMostWays = 8;

// Room for two sets of lines side by side, at whole cache lines.
class Bench {
 public:
  explicit Bench(i64 numbers) : size_((numbers * loops().fourier.ways + 23) / 8 * 8), room_(room<double>(2 * size_ + 8)) {}
  double* a() const { return room_.get() + (-(reinterpret_cast<std::intptr_t>(room_.get()) >> 3) & 7); }
  double* b() const { return a() + size_; }

 private:
  i64 size_;
  std::unique_ptr<double[]> room_;
};

enum class Kind { complex, ahead, back };  // complex to complex, real to complex, complex to real

struct Task {
  const Plan& plan;
  Kind kind;
  bool forward, mirrored;  // mirrored: the second half of the spectrum of real numbers too
  double factor;
  i64 xs, ys;  // steps along a line, in doubles
};

// `ways` lines at once.
bool short_lines(const Task& t, const Bench& bench, const double* const* x, double* const* y) {
  const FourierLoops& f = loops().fourier;
  const Plan& p = t.plan;
  const i64 n = p.n, w = f.ways, pairs = (n - 1) / 2;
  double *a = bench.a(), *b = bench.b();
  if (t.kind == Kind::complex) {
    f.read_pairs(x, t.xs, n, false, a);
    const double* made = f.complex(p.first.list.data(), p.first.count(), t.forward, a, b);
    return f.write_pairs(made, n, t.factor, false, y, t.ys);
  }
  if (t.kind == Kind::ahead) {
    f.read(x, t.xs, n, a);
    const double* made;
    if (p.halved) {
      made = f.complex(p.first.list.data(), p.first.count(), true, a, b);
      double* other = made == a ? b : a;
      f.split(made, p.inner, p.folds.data(), other);
      made = other;
    } else {
      made = f.real(p.first.list.data(), p.first.count(), true, a, b);
    }
    bool right = true;
    double* at[kMostWays];
    for (i64 k = 0; k < w; ++k) {
      at[k] = y[k] + t.ys;
      y[k][0] = made[k] * t.factor, y[k][1] = 0;
      right &= std::isfinite(y[k][0]);
      if (n % 2 == 0) {
        double* end = y[k] + n / 2 * t.ys;
        end[0] = made[(n - 1) * w + k] * t.factor, end[1] = 0;
        right &= std::isfinite(end[0]);
      }
    }
    right &= f.write_pairs(made + w, pairs, t.factor, !t.forward, at, t.ys);
    if (t.mirrored)
      for (i64 k = 0; k < w; ++k) {
        double* line = y[k];
        line[1] = -0.0;
        if (n % 2 == 0) line[n / 2 * t.ys + 1] = -0.0;
        for (i64 j = 1; j <= pairs; ++j) line[(n - j) * t.ys] = line[j * t.ys], line[(n - j) * t.ys + 1] = -line[j * t.ys + 1];
      }
    return right;
  }
  const double* at[kMostWays];
  for (i64 k = 0; k < w; ++k) {
    at[k] = x[k] + t.xs;
    a[k] = x[k][0];
    if (n % 2 == 0) a[(n - 1) * w + k] = x[k][n / 2 * t.xs];
  }
  f.read_pairs(at, t.xs, pairs, t.forward, a + w);
  const double* made;
  if (p.halved) {
    f.joined(a, p.inner, p.folds.data(), b);
    made = f.complex(p.first.list.data(), p.first.count(), false, b, a);
  } else {
    made = f.real(p.first.list.data(), p.first.count(), false, a, b);
  }
  return f.write(made, n, t.factor, y, t.ys);
}

// A long complex transform from x to y, which may be the same place, by way of
// `held`: the numbers as a table of `one` rows by `two` columns.
bool long_line(const Plan& p, const double* x, bool ahead, double factor, double* y, double* held) {
  const FourierLoops& f = loops().fourier;
  const i64 w = f.ways, one = p.one, two = p.two, work = 16 * p.inner;
  const Roots& roots = p.halved ? *p.halves : *p.roots;
  std::atomic<bool> right{true};
  const i64 columns = (two + w - 1) / w, rows = (one + w - 1) / w;
  ranges(columns, parts(columns, work, kShare), [&](i64 lo, i64 hi) {
    const Bench bench(2 * one);
    const double* from[kMostWays];
    for (i64 c = lo; c < hi; ++c) {
      const i64 at = c * w, lines = std::min(w, two - at);
      for (i64 k = 0; k < w; ++k) from[k] = x + 2 * (at + std::min(k, lines - 1));
      f.read_pairs(from, 2 * two, one, false, bench.a());
      const double* made = f.complex(p.first.list.data(), p.first.count(), ahead, bench.a(), bench.b());
      f.twist(made, one, at, lines, roots.view(), ahead, p.as_table, held + 2 * at, two);
    }
  });
  ranges(rows, parts(rows, work, kShare), [&](i64 lo, i64 hi) {
    const Bench bench(2 * two);
    const double* from[kMostWays];
    double* to[kMostWays];
    bool good = true;
    for (i64 c = lo; c < hi; ++c) {
      const i64 at = c * w;
      for (i64 k = 0; k < w; ++k) {
        const i64 row = std::min(at + k, one - 1);
        from[k] = held + 2 * two * row;
        to[k] = y + 2 * row;
      }
      f.read_pairs(from, 2, two, false, bench.a());
      const double* made = f.complex(p.second.list.data(), p.second.count(), ahead, bench.a(), bench.b());
      good &= f.write_pairs(made, two, factor, false, to, 2 * one);
    }
    if (!good) right = false;
  });
  return right;
}

// f(lo, hi) for the pairs k and half - k of a long line, k from 1 on.
template <class F>
void folded(i64 half, F&& f) {
  const i64 pairs = half / 2;
  ranges(pairs, parts(pairs, 16 * pairs, kShare), [&](i64 lo, i64 hi) { f(lo + 1, hi + 1); });
}

bool long_real(const Task& t, const double* x, double* y, double* held) {
  const Plan& p = t.plan;
  const i64 half = p.inner, n = p.n;
  const Roots& roots = *p.roots;
  std::atomic<bool> right{true};
  if (t.kind == Kind::ahead) {
    if (!long_line(p, x, true, 1.0, y, held)) return false;
    const double r = y[0], i = y[1], sign = t.forward ? 1 : -1;
    folded(half, [&](i64 lo, i64 hi) {
      double odd = 0;
      for (i64 k = lo; k < hi; ++k) {
        const i64 l = half - k;
        const double ar = y[2 * k], ai = y[2 * k + 1], br = y[2 * l], bi = y[2 * l + 1];
        double w[2];
        roots.at(k, w);
        const double er = ar + br, ei = ai - bi, dr = ai + bi, di = br - ar;
        const double o = dr * w[0] + di * w[1], q = di * w[0] - dr * w[1];
        const double lr = 0.5 * (er + o) * t.factor, li = 0.5 * (ei + q) * t.factor;
        const double hr = 0.5 * (er - o) * t.factor, hi_ = 0.5 * (q - ei) * t.factor;
        odd += (lr - lr) + (li - li) + (hr - hr) + (hi_ - hi_);
        y[2 * k] = lr, y[2 * k + 1] = sign * li;
        y[2 * l] = hr, y[2 * l + 1] = sign * hi_;
      }
      if (!(odd == 0)) right = false;
    });
    y[0] = (r + i) * t.factor, y[1] = 0;
    y[2 * half] = (r - i) * t.factor, y[2 * half + 1] = 0;
    if (!std::isfinite(y[0]) || !std::isfinite(y[2 * half])) return false;
    if (t.mirrored) {
      y[1] = -0.0, y[2 * half + 1] = -0.0;
      ranges(half - 1, parts(half - 1, 4 * half), [&](i64 lo, i64 hi) {
        for (i64 k = lo + 1; k <= hi; ++k) y[2 * (n - k)] = y[2 * k], y[2 * (n - k) + 1] = -y[2 * k + 1];
      });
    }
    return right;
  }
  const double sign = t.forward ? -1 : 1, first = x[0], last = x[2 * half];
  folded(half, [&](i64 lo, i64 hi) {
    for (i64 k = lo; k < hi; ++k) {
      const i64 l = half - k;
      const double ar = x[2 * k], ai = sign * x[2 * k + 1], br = x[2 * l], bi = -(sign * x[2 * l + 1]);
      double w[2];
      roots.at(k, w);
      const double er = ar + br, ei = ai + bi, dr = ar - br, di = ai - bi;
      const double o = dr * w[0] - di * w[1], q = dr * w[1] + di * w[0];
      y[2 * k] = er + -q, y[2 * k + 1] = ei + o;
      y[2 * l] = er + q, y[2 * l + 1] = -ei + o;
    }
  });
  y[0] = first + last, y[1] = first - last;
  return long_line(p, y, false, t.factor, y, held);
}

template <class T>
bool is_wide(const py::array& x) {
  return x.dtype().char_() == py::dtype::of<T>().char_() && x.dtype().byteorder() != '>' && (x.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_);
}

// Transforms along an axis of x into y. The types say which kind; the numbers
// of y along the axis, how many real ones come back; `mirrored` asks for the
// whole spectrum of real ones. True if y is right; None if this is not for us,
// or a number is not finite. With a limit, x is first looked at for numbers
// beyond it, and nothing happens if there are any.
py::object fourier(const py::array& x, int axis, py::array& y, bool forward, double factor, bool mirrored, double limit) {
  using C = std::complex<double>;
  const bool from_real = is_wide<double>(x), to_real = is_wide<double>(y);
  if ((!from_real && !is_wide<C>(x)) || (!to_real && !is_wide<C>(y)) || (from_real && to_real)) return py::none();
  const int d = static_cast<int>(x.ndim());
  if (y.ndim() != d || axis < 0 || axis >= d || x.size() == 0 || !y.writeable()) return py::none();
  const i64 n = to_real ? y.shape(axis) : x.shape(axis), alone = d == 1;
  const bool real = from_real || to_real;
  if (to_real ? x.shape(axis) != n / 2 + 1 : y.shape(axis) != (from_real && !mirrored ? n / 2 + 1 : n)) return py::none();
  if (!Plan::fits(n, real, alone)) return py::none();
  // The other axes, those with the longest steps first.
  struct Axis {
    i64 n, xs, ys;
  };
  std::vector<Axis> others;
  i64 lines = 1;
  for (int k = 0; k < d; ++k) {
    if (x.strides(k) % 8 || y.strides(k) % 8) return py::none();
    if (k == axis) continue;
    if (x.shape(k) != y.shape(k)) return py::none();
    others.push_back({x.shape(k), x.strides(k) / 8, y.strides(k) / 8});
    lines *= x.shape(k);
  }
  std::stable_sort(others.begin(), others.end(), [](const Axis& a, const Axis& b) { return std::abs(a.ys) > std::abs(b.ys); });
  const auto plan = plan_of(n, real, alone);
  const auto* from = static_cast<const double*>(x.data());
  auto* to = static_cast<double*>(y.mutable_data());
  const Task task{*plan, from_real ? Kind::ahead : to_real ? Kind::back : Kind::complex, forward, mirrored, factor, x.strides(axis) / 8, y.strides(axis) / 8};
  if (plan->is_long() && (task.xs != (from_real ? 1 : 2) || task.ys != (to_real ? 1 : 2))) return py::none();
  if (static_cast<const void*>(from) == to && real) return py::none();
  const auto place = [&](i64 line, const double*& a, double*& b) {
    a = from, b = to;
    for (auto axis_ = others.rbegin(); axis_ != others.rend(); ++axis_) {
      const i64 k = line % axis_->n;
      line /= axis_->n;
      a += k * axis_->xs, b += k * axis_->ys;
    }
  };
  std::atomic<bool> right{true};
  {
    const py::gil_scoped_release free;
    const i64 work = 8 * lines * n;
    if (limit > 0) {
      ranges(lines, parts(lines, work, kShare), [&](i64 lo, i64 hi) {
        for (i64 l = lo; l < hi && right; ++l) {
          const double* a;
          double* b;
          place(l, a, b);
          bool good = true;
          for (i64 j = 0; j < n; ++j) good &= std::abs(a[j * task.xs]) < limit && std::abs(a[j * task.xs + 1]) < limit;
          if (!good) right = false;
        }
      });
      if (!right) return py::none();
    }
    if (plan->is_long()) {
      const auto line = [&](i64 l, double* held) {
        const double* a;
        double* b;
        place(l, a, b);
        if (!(real ? long_real(task, a, b, held) : long_line(*plan, a, forward, factor, b, held))) right = false;
      };
      if (lines >= api().threads()) {
        ranges(lines, parts(lines, work, kShare), [&](i64 lo, i64 hi) {
          const Held held(2 * plan->inner);
          for (i64 l = lo; l < hi && right; ++l) line(l, held.get());
        });
      } else {
        const Held held(2 * plan->inner);
        for (i64 l = 0; l < lines && right; ++l) line(l, held.get());
      }
    } else {
      const i64 ways = loops().fourier.ways, groups = (lines + ways - 1) / ways;
      ranges(groups, parts(groups, work, kShare), [&](i64 lo, i64 hi) {
        const Bench bench(n * (real ? 1 : 2) + 2);
        const double* a[kMostWays];
        double* b[kMostWays];
        bool good = true;
        for (i64 g = lo; g < hi; ++g) {
          for (i64 k = 0; k < ways; ++k) place(std::min(g * ways + k, lines - 1), a[k], b[k]);
          good &= short_lines(task, bench, a, b);
        }
        if (!good) right = false;
      });
    }
  }
  return right ? py::object(py::bool_(true)) : py::object(py::none());
}

// Fills the second half along axis `half` of the spectrum of a real matrix,
// each number the conjugate of the one at minus its place on both axes.
bool mirror(py::array& y, int half) {
  using C = std::complex<double>;
  if (!is_wide<C>(y) || y.ndim() != 2 || !y.writeable() || y.size() == 0) return false;
  const i64 rows = y.shape(0), columns = y.shape(1), down = y.strides(0) / 16, along = y.strides(1) / 16;
  auto* data = static_cast<C*>(y.mutable_data());
  const auto at = [&](i64 i, i64 j) -> C& { return data[i * down + j * along]; };
  const py::gil_scoped_release free;
  const i64 count = parts(rows, 2 * rows * columns);
  if (half == 1) {
    ranges(rows, count, [&](i64 lo, i64 hi) {
      for (i64 i = lo; i < hi; ++i) {
        const i64 other = i ? rows - i : 0;
        for (i64 j = 1; j <= (columns - 1) / 2; ++j) at(other, columns - j) = std::conj(at(i, j));
      }
    });
    for (i64 i = 0; i <= rows / 2; ++i) {
      const i64 other = i ? rows - i : 0;
      at(other, 0) = std::conj(at(i, 0));
      if (columns % 2 == 0) at(other, columns / 2) = std::conj(at(i, columns / 2));
    }
  } else {
    const auto line = [&](i64 i, i64 last) {
      const i64 other = i ? rows - i : 0;
      at(other, 0) = std::conj(at(i, 0));
      for (i64 j = 1; j <= last; ++j) at(other, columns - j) = std::conj(at(i, j));
    };
    ranges((rows - 1) / 2, count, [&](i64 lo, i64 hi) {
      for (i64 i = lo + 1; i <= hi; ++i) line(i, columns - 1);
    });
    line(0, columns / 2);
    if (rows % 2 == 0) line(rows / 2, columns / 2);
  }
  return true;
}

// ---- There and back --------------------------------------------------------

// The lines of an array along one axis, of which those next to each other in
// `alike` have neighbouring numbers too. Axes of one place are walked in place.
struct Lines {
  std::vector<i64> shape, steps;
  const double* data;
  i64 n, step;

  Lines(const py::array& x, int axis, const py::array& alike) : data(static_cast<const double*>(x.data())), n(x.shape(axis)), step(x.strides(axis) / 8) {
    for (int k = 0; k < x.ndim(); ++k)
      if (k != axis) shape.push_back(alike.shape(k)), steps.push_back(x.shape(k) == 1 ? 0 : x.strides(k) / 8);
  }
  i64 place(i64 line) const {
    i64 at = 0;
    for (std::size_t k = shape.size(); k-- > 0; line /= shape[k]) at += line % shape[k] * steps[k];
    return at;
  }
  // The first numbers of a line, then zeros.
  void copy(i64 at, i64 many, double* to) const {
    const i64 given = std::min(many, n);
    const double* from = data + at;
    ranges(many, parts(many, many, kShare), [&](i64 lo, i64 hi) {
      const i64 end = std::clamp(given, lo, hi);
      if (step == 1) copy_numbers(from + lo, end - lo, to + lo);
      else
        for (i64 i = lo; i < end; ++i) to[i] = from[i * step];
      std::fill(to + end, to + hi, 0.0);
    });
  }
};

bool steps_of_whole_numbers(const py::array& x) {
  for (int k = 0; k < x.ndim(); ++k)
    if (x.strides(k) % 8) return false;
  return x.size() > 0;
}

// One line, or `ways` short ones: half the spectrum of real numbers and back,
// both from place to place in the same memory.
bool there_and_back(const Plan& plan, Kind kind, double factor, const Bench* bench, i64 width, double* x, double* held) {
  const bool ahead = kind == Kind::ahead;
  const Task task{plan, kind, ahead, false, factor, ahead ? 1 : 2, ahead ? 2 : 1};
  if (plan.is_long()) return long_real(task, x, x, held);
  const double* from[kMostWays];
  double* to[kMostWays];
  for (i64 k = 0; k < loops().fourier.ways; ++k) from[k] = to[k] = x + k * width;
  return short_lines(task, *bench, from, to);
}

// Places first ... of the circular convolution of the lines of a and b, with
// zeros up to n numbers. An axis of one place goes with every place of the
// other's. False if this is not for us or a number is not finite.
bool convolve(const py::array& a, const py::array& b, int axis, i64 n, i64 first, bool fused, double factor, py::array& out) {
  const int d = static_cast<int>(out.ndim());
  for (const py::array* x : {&a, &b, static_cast<const py::array*>(&out)})
    if (x->ndim() != d || !is_wide<double>(*x) || !steps_of_whole_numbers(*x)) return false;
  if (axis < 0 || axis >= d || !out.writeable() || first < 0 || first + out.shape(axis) > n || a.shape(axis) > n || b.shape(axis) > n) return false;
  for (int k = 0; k < d; ++k)
    if (k != axis && !((a.shape(k) == out.shape(k) || a.shape(k) == 1) && (b.shape(k) == out.shape(k) || b.shape(k) == 1))) return false;
  if (!Plan::fits(n, true, d == 1)) return false;
  const auto plan = plan_of(n, true, d == 1);
  const Lines one(a, axis, out), two(b, axis, out), made(out, axis, out);
  auto* to = static_cast<double*>(out.mutable_data());
  const i64 ways = plan->is_long() ? 1 : loops().fourier.ways, lines = out.size() / made.n, groups = (lines + ways - 1) / ways;
  const i64 width = (n + 9) / 8 * 8, bins = n / 2 + 1;
  std::atomic<bool> right{true};
  const py::gil_scoped_release free;
  const i64 count = lines >= api().threads() || !plan->is_long() ? parts(groups, 24 * lines * n, kShare) : 1;
  ranges(groups, count, [&](i64 lo, i64 hi) {
    const Held held((2 * ways + 1) * width);
    const Bench bench(plan->is_long() ? 0 : n + 2);
    double *x = held.get(), *y = x + ways * width, *more = y + ways * width;
    i64 there[kMostWays];
    bool known = false;
    for (i64 g = lo; g < hi && right; ++g) {
      i64 from[kMostWays];
      for (i64 k = 0; k < ways; ++k) from[k] = std::min(g * ways + k, lines - 1);
      for (i64 k = 0; k < ways; ++k) one.copy(one.place(from[k]), n, x + k * width);
      bool good = there_and_back(*plan, Kind::ahead, 1.0, &bench, width, x, more);
      bool same = known;
      for (i64 k = 0; k < ways; ++k) same = same && there[k] == two.place(from[k]);
      if (!same) {
        for (i64 k = 0; k < ways; ++k) {
          there[k] = two.place(from[k]);
          two.copy(there[k], n, y + k * width);
        }
        good = good && there_and_back(*plan, Kind::ahead, 1.0, &bench, width, y, more);
        known = true;
      }
      for (i64 k = 0; good && k < ways; ++k) good = product_line(x + k * width, y + k * width, bins, fused);
      good = good && there_and_back(*plan, Kind::back, factor, &bench, width, x, more);
      if (!good) {
        right = false;
        break;
      }
      for (i64 k = 0; k < ways && g * ways + k < lines; ++k) {
        double* place = to + made.place(from[k]);
        const double* p = x + k * width + first;
        ranges(made.n, parts(made.n, made.n, kShare), [&](i64 i, i64 end) {
          if (made.step == 1) copy_numbers(p + i, end - i, place + i);
          else
            for (; i < end; ++i) place[i * made.step] = p[i];
        });
      }
    }
  });
  return right;
}

// The analytic signals of the lines of x, cut or with zeros to the length of
// out: the spectrum with twice its first half and nothing in its second.
bool analytic(const py::array& x, int axis, double factor, py::array& out) {
  const int d = static_cast<int>(out.ndim());
  if (x.ndim() != d || !is_wide<double>(x) || !is_wide<std::complex<double>>(out) || !plain(out) || !steps_of_whole_numbers(x)) return false;
  if (axis < 0 || axis >= d || !out.writeable()) return false;
  const i64 n = out.shape(axis);
  for (int k = 0; k < d; ++k)
    if (k != axis && x.shape(k) != out.shape(k)) return false;
  const bool alone = d == 1;
  if (!Plan::fits(n, true, alone) || !Plan::fits(n, false, alone)) return false;
  const auto real = plan_of(n, true, alone), whole = plan_of(n, false, alone);
  const Lines given(x, axis, out), made(out, axis, out);
  auto* to = static_cast<double*>(out.mutable_data());
  const bool is_long = real->is_long() || whole->is_long(), next = made.step == 2;
  const i64 ways = is_long ? 1 : loops().fourier.ways, lines = out.size() / n, groups = (lines + ways - 1) / ways, width = 2 * n + 8;
  std::atomic<bool> right{true};
  const py::gil_scoped_release free;
  const i64 count = lines >= api().threads() || !is_long ? parts(groups, 24 * lines * n, kShare) : 1;
  ranges(groups, count, [&](i64 lo, i64 hi) {
    const Held held(2 * n + ways * width);
    const Bench bench(2 * n + 2), several(is_long ? (2 * n + 2) : 0);
    const FourierLoops& f = loops().fourier;
    for (i64 g = lo; g < hi && right; ++g) {
      double *line[kMostWays], *place[kMostWays];
      const double* from[kMostWays];
      for (i64 k = 0; k < f.ways; ++k) {
        const i64 l = std::min(g * ways + std::min(k, ways - 1), lines - 1);
        place[k] = to + made.place(l);
        // In the results, or where they are not in a row or not wanted, beside.
        line[k] = next && g * ways + k < lines && k < ways ? place[k] : held.get() + 2 * n + std::min(k, ways - 1) * width;
        from[k] = line[k];
        if (k < ways) given.copy(given.place(l), n, line[k]);
      }
      const auto pass = [&](const Plan& plan, Kind kind, bool forward, double scale) {
        const Task task{plan, kind, forward, false, scale, kind == Kind::ahead ? 1 : 2, 2};
        if (plan.is_long()) return kind == Kind::ahead ? long_real(task, line[0], line[0], held.get()) : long_line(plan, line[0], false, scale, line[0], held.get());
        if (!is_long) return short_lines(task, bench, from, line);
        // One of the two is long: the other for the same line in each lane.
        const double* same[kMostWays];
        double* all[kMostWays];
        for (i64 k = 0; k < f.ways; ++k) same[k] = line[0], all[k] = line[0];
        return short_lines(task, several, same, all);
      };
      bool good = pass(*real, Kind::ahead, true, 1.0);
      for (i64 k = 0; good && k < ways; ++k) {
        // These two are their own conjugates.
        line[k][1] = -0.0;
        if (n % 2 == 0) line[k][n + 1] = -0.0;
        std::fill(line[k] + 2 * (n / 2 + 1), line[k] + 2 * n, 0.0);
        one_sided_line(line[k], n, (n + 1) / 2, n / 2 + 1);
      }
      good = good && pass(*whole, Kind::complex, false, factor);
      if (!good) {
        right = false;
        break;
      }
      if (!next)
        for (i64 k = 0; k < ways && g * ways + k < lines; ++k)
          for (i64 i = 0; i < n; ++i) place[k][i * made.step] = line[k][2 * i], place[k][i * made.step + 1] = line[k][2 * i + 1];
    }
  });
  return right;
}

// ---- Spectra of the segments of a signal -----------------------------------

TURBO_CLONES double plain_block(const double* x, i64 lo, i64 n) {
  return block_sum(lo, n, [x](i64 i) TURBO_LAMBDA { return x[i]; });
}
double sum_of(const double* x, i64 n) {
  return 0.0 + halves(0, n, [x](i64 lo, i64 many) { return plain_block(x, lo, many); });
}

TURBO_CLONES void windowed(const double* x, double mean, const double* window, i64 n, double* to) {
  for (i64 i = 0; i < n; ++i) to[i] = (x[i] - mean) * window[i];
}
TURBO_CLONES void windowed(const double* x, const double* window, i64 n, double* to) {
  for (i64 i = 0; i < n; ++i) to[i] = x[i] * window[i];
}

// The squares of n complex numbers.
TURBO_CLONES void powers(const double* z, i64 n, double* to) {
  for (i64 i = 0; i < n; ++i) to[i] = z[2 * i] * z[2 * i] + z[2 * i + 1] * z[2 * i + 1];
}
#if defined(__x86_64__) && defined(__GNUC__)
// conj(z) * z where numpy rounds once.
__attribute__((target("avx2,fma"))) void powers_fused(const double* z, i64 n, double* to) {
  for (i64 i = 0; i < n; ++i) {
    const __m128d r = _mm_load_sd(z + 2 * i), m = _mm_load_sd(z + 2 * i + 1);
    to[i] = _mm_cvtsd_f64(_mm_fmadd_sd(r, r, _mm_mul_sd(m, m)));
  }
}
#endif

// numpy tells of numbers too large; then it is to do the work.
TURBO_CLONES bool finite(const double* x, i64 n) {
  double odd = 0;
  for (i64 i = 0; i < n; ++i) odd += x[i] - x[i];
  return odd == 0;
}

// What becomes of the spectra. The first two have one row a frequency, the
// others one a segment. averages: the squares, twice where they stand for two
// frequencies, and their mean over the segments.
enum class Made : int { numbers, squares, scaled_numbers, scaled_squares, averages };

struct Segments {
  const Task& task;
  const double* window;
  i64 length, step, count, bins;
  bool level, by_blocks;  // less their mean, added up in blocks or one by one
  Made made;
  bool fused;
  double scale;
};

// Segments lo ... hi of the line from x on, with `along` between its numbers.
bool some_segments(const Segments& s, const double* x, i64 along, i64 lo, i64 hi, double* out) {
  const i64 ways = loops().fourier.ways, n = s.task.plan.n, w = s.length;
  constexpr i64 kRows = 8;  // a row of results a frequency gets so many at a time
  const Bench bench(n + 2);
  const auto rows = room<double>(kRows * n), line = room<double>(w), spectra = room<double>(2 * (kRows + kMostWays) * s.bins), power = room<double>(s.bins);
  std::fill_n(rows.get(), kRows * n, 0.0);
  bool right = true;
  for (i64 first = lo; first < hi; first += kRows) {
    const i64 many = std::min(kRows, hi - first);
    for (i64 k = 0; k < many; ++k) {
      const double* from = x + (first + k) * s.step * along;
      if (along != 1) {
        for (i64 i = 0; i < w; ++i) line[i] = from[i * along];
        from = line.get();
      }
      if (s.level) {
        double sum = 0.0;
        if (s.by_blocks) sum = sum_of(from, w);
        else
          for (i64 i = 0; i < w; ++i) sum += from[i];
        windowed(from, sum / static_cast<double>(w), s.window, w, rows.get() + k * n);
      } else {
        windowed(from, s.window, w, rows.get() + k * n);
      }
    }
    for (i64 k = 0; k < many; k += ways) {
      const double* a[kMostWays];
      double* b[kMostWays];
      for (i64 l = 0; l < ways; ++l) {
        a[l] = rows.get() + std::min(k + l, many - 1) * n;
        b[l] = spectra.get() + 2 * std::min(k + l, many - 1) * s.bins;
      }
      right &= short_lines(s.task, bench, a, b);
    }
    if (s.made == Made::numbers || s.made == Made::squares) {
      if (s.made == Made::squares)
        for (i64 k = 0; k < many; ++k) {
          double* z = spectra.get() + 2 * k * s.bins;
          powers(z, s.bins, z);
          right &= finite(z, s.bins);
        }
      for (i64 f = 0; f < s.bins; ++f)
        if (s.made == Made::squares)
          for (i64 k = 0; k < many; ++k) out[f * s.count + first + k] = spectra[2 * k * s.bins + f];
        else
          for (i64 k = 0; k < many; ++k) {
            out[2 * (f * s.count + first + k)] = spectra[2 * (k * s.bins + f)];
            out[2 * (f * s.count + first + k) + 1] = spectra[2 * (k * s.bins + f) + 1];
          }
      continue;
    }
    for (i64 k = 0; k < many; ++k) {
      const double* z = spectra.get() + 2 * k * s.bins;
      double* to = out + 2 * (first + k) * s.bins;
      if (s.made == Made::scaled_numbers) {
        for (i64 f = 0; f < s.bins; ++f) {
          to[2 * f] = z[2 * f] * s.scale - z[2 * f + 1] * 0.0;
          to[2 * f + 1] = z[2 * f] * 0.0 + z[2 * f + 1] * s.scale;
        }
        right &= finite(to, 2 * s.bins);
        continue;
      }
#if defined(__x86_64__) && defined(__GNUC__)
      if (s.fused) powers_fused(z, s.bins, power.get());
      else powers(z, s.bins, power.get());
#else
      powers(z, s.bins, power.get());
#endif
      // All but the first, and the last of an even length, stand for two.
      const i64 end = n % 2 ? s.bins : s.bins - 1;
      for (i64 f = 0; f < s.bins; ++f) to[2 * f] = power[f] * s.scale, to[2 * f + 1] = 0;
      for (i64 f = 1; f < end; ++f) to[2 * f] *= 2;
      right &= finite(to, 2 * s.bins);
    }
  }
  return right;
}

// The spectra of segments of `window` numbers, a step apart, along the last
// axis of x, with zeros up to n numbers. True if out is right.
bool segments(const py::array& x, const py::array_t<double, py::array::c_style>& window, i64 step, i64 n, bool level, bool by_blocks, int made, bool fused, double scale, py::array& out,
              i64 averaged) {
  const int d = static_cast<int>(x.ndim());
  if (d < 1 || !is_wide<double>(x) || x.size() == 0 || window.ndim() != 1 || step < 1 || made < 0 || made > 4) return false;
  if (!(made == 1 ? is_wide<double>(out) : is_wide<std::complex<double>>(out)) || !plain(out) || !out.writeable()) return false;
  const i64 w = window.size(), length = x.shape(d - 1), bins = n / 2 + 1;
  // A ShortTimeFFT hands the segments of a single line to scipy.fft one by one.
  const bool averages = made == static_cast<int>(Made::averages), alone = d == 1 && (made < 2 || averages);
  if (w < 1 || w > n || w > length || !Plan::fits(n, true, alone)) return false;
#if !(defined(__x86_64__) && defined(__GNUC__))
  if (fused) return false;
#endif
  for (int k = 0; k < d; ++k)
    if (x.strides(k) % 8) return false;
  const i64 lines = x.size() / length;
  const i64 count = averages ? averaged : out.size() / (lines * bins);
  if (count < 1 || out.size() != lines * bins * (averages ? 1 : count) || (count - 1) * step + w > length) return false;
  const auto plan = plan_of(n, true, alone);
  if (plan->is_long()) return false;
  const Task task{*plan, Kind::ahead, true, false, 1.0, 1, 2};
  const Segments s{task, window.data(), w, step, count, bins, level, by_blocks, averages ? Made::squares : static_cast<Made>(made), fused, scale};
  const auto* from = static_cast<const double*>(x.data());
  auto* to = static_cast<double*>(out.mutable_data());
  const i64 size = made == 1 ? 1 : 2, along = x.strides(d - 1) / 8;
  std::atomic<bool> right{true};
  const py::gil_scoped_release free;
  const auto line_at = [&](i64 line) {
    const double* a = from;
    for (i64 k = d - 2; k >= 0; --k) {
      a += line % x.shape(k) * (x.strides(k) / 8);
      line /= x.shape(k);
    }
    return a;
  };
  if (averages) {
    // One line after the other in parts, or lines side by side.
    const bool apart = 2 * lines < api().threads();
    const auto whole = [&](i64 line, double* held) {
      const i64 groups = (count + 7) / 8, work = count * 12 * n;
      ranges(groups, apart ? parts(groups, work, kShare) : 1, [&](i64 lo, i64 hi) {
        if (!some_segments(s, line_at(line), along, lo * 8, std::min(hi * 8, count), held)) right = false;
      });
      ranges(bins, apart ? parts(bins, 2 * bins * count, kShare) : 1, [&](i64 lo, i64 hi) {
        for (i64 f = lo; f < hi; ++f) {
          double* row = held + f * count;
          if (f > 0 && (n % 2 || f < bins - 1))
            for (i64 k = 0; k < count; ++k) row[k] *= 2;
          const double mean = count > 1 ? sum_of(row, count) / static_cast<double>(count) : row[0];
          double* place = to + 2 * (line * bins + f);
          place[0] = mean, place[1] = 0;
          if (!std::isfinite(mean)) right = false;
        }
      });
    };
    if (apart) {
      const Held held(bins * count);
      for (i64 line = 0; line < lines; ++line) whole(line, held.get());
      return right;
    }
    ranges(lines, parts(lines, lines * count * 12 * n, kShare), [&](i64 lo, i64 hi) {
      const auto held = room<double>(bins * count);
      for (i64 line = lo; line < hi; ++line) whole(line, held.get());
    });
    return right;
  }
  const i64 all = lines * count, groups = (all + 7) / 8;
  ranges(groups, parts(groups, all * 12 * n, kShare), [&](i64 lo, i64 hi) {
    for (i64 at = lo * 8, end = std::min(hi * 8, all); at < end;) {
      const i64 line = at / count, first = at % count, last = std::min(count, first + end - at);
      if (!some_segments(s, line_at(line), along, first, last, to + line * count * bins * size)) right = false;
      at += last - first;
    }
  });
  return right;
}

}  // namespace

void add_fourier(py::module_& m) {
  m.def("fourier", &fourier, py::arg("x"), py::arg("axis"), py::arg("y").noconvert(), py::arg("forward"), py::arg("factor"), py::arg("mirrored") = false, py::arg("limit") = 0.0);
  m.def("fourier_segments", &segments, py::arg("x"), py::arg("window"), py::arg("step"), py::arg("n"), py::arg("level"), py::arg("by_blocks"),
        py::arg("made"), py::arg("fused"), py::arg("scale"), py::arg("out").noconvert(), py::arg("averaged") = 0);
  m.def("fourier_convolve", &convolve, py::arg("a"), py::arg("b"), py::arg("axis"), py::arg("n"), py::arg("first"), py::arg("fused"), py::arg("factor"),
        py::arg("out").noconvert());
  m.def("fourier_analytic", &analytic, py::arg("x"), py::arg("axis"), py::arg("factor"), py::arg("out").noconvert());
  m.def("fourier_mirror", &mirror, py::arg("y").noconvert(), py::arg("half"));
  m.def("has_fourier", [](i64 n, bool real, bool alone, i64 lines) { return Plan::fits(n, real, alone) && Plan::pays(n, real, alone, lines); }, py::arg("n"),
        py::arg("real"), py::arg("alone"), py::arg("lines"));
  m.def("has_segments", &Plan::cuts, py::arg("n"), py::arg("alone"), py::arg("count"));
}

}  // namespace turbosci
