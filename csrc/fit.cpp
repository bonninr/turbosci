// Least squares after Levenberg and Marquardt, as in MINPACK (lmdif), for a
// function in Python: the same steps in the same order, so the same bits. Sums
// run from the first equation to the last, so a step of one waits for the step
// before; they are taken for several columns at once.
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "held.h"
#include "lines.h"

namespace turbosci {
namespace {

using py::object;

constexpr double kEps = 2.220446049250313e-16, kTiny = 2.2250738585072014e-308;
constexpr i64 kFew = 200;  // numbers whose norm is taken with a look at each
const double kGiant = std::pow(2.0, 63.5), kDwarf = 0.5 / kGiant;

double squared(double x) { return x * x; }

// The Euclidean norm, for numbers of any size.
double norm_of_any(i64 n, const double* x, i64 step = 1) {
  double s1 = 0, s2 = 0, s3 = 0, most1 = 0, most3 = 0;
  const double giant = kGiant / static_cast<double>(static_cast<int>(n));
  for (i64 i = 0; i < n; ++i) {
    const double a = std::fabs(x[i * step]);
    if (a <= kDwarf || a >= giant) {
      if (a > kDwarf) {
        if (a > most1) s1 = 1.0 + s1 * squared(most1 / a), most1 = a;
        else s1 += squared(a / most1);
      } else if (a > most3) {
        s3 = 1.0 + s3 * squared(most3 / a), most3 = a;
      } else if (a != 0.0) {
        s3 += squared(a / most3);
      }
    } else {
      s2 += a * a;
    }
  }
  if (s1 != 0.0) return most1 * std::sqrt(s1 + (s2 / most1) / most1);
  if (s2 != 0.0) {
    if (s2 >= most3) return std::sqrt(s2 * (1.0 + (most3 / s2) * (most3 * s3)));
    return std::sqrt(most3 * ((s2 / most3) + (most3 * s3)));
  }
  return most3 * std::sqrt(s3);
}

// Whether any number is so close to 0, but not 0, that norms scale it.
TURBO_CLONES bool has_dwarfs(const double* x, i64 n) {
  i64 any = 0;
  for (i64 i = 0; i < n; ++i) any |= static_cast<i64>(std::fabs(x[i]) <= kDwarf) & static_cast<i64>(x[i] != 0.0);
  return any != 0;
}
// Whether a sum of squares is the square of the norm: without dwarfs, and of
// n numbers of which none is a giant.
bool is_usual(double sum, i64 n) { return sum < squared(kGiant / static_cast<double>(n)) * 0.5; }

double norm(i64 n, const double* x) {
  if (n <= kFew) return norm_of_any(n, x);
  double sum = 0;
  for (i64 i = 0; i < n; ++i) sum += x[i] * x[i];
  return is_usual(sum, n) && !has_dwarfs(x, n) ? std::sqrt(sum) : norm_of_any(n, x);
}

TURBO_CLONES void slopes(const double* now, const double* before, double h, i64 n, double* out) {
  for (i64 i = 0; i < n; ++i) out[i] = (now[i] - before[i]) / h;
}
TURBO_CLONES void divided(const double* x, double by, i64 n, double* out) {
  for (i64 i = 0; i < n; ++i) out[i] = x[i] / by;
}

// The matrix of slopes with m rows (equations) and n columns (unknowns), and
// its triangle R after reflections, with the columns in the order of `pivots`.
constexpr i64 kTogether = 6;  // columns whose sums take no longer than one
constexpr i64 kChunk = 32;    // rows, few enough that the processor overlaps the next ones

// sum[k] += v[i] * x[k][i], in the order of i, for K columns at once.
template <int K>
TURBO_INLINE void add_products(const double* v, double* const* x, i64 lo, i64 hi, double* sum) {
  double s[K];
  for (int k = 0; k < K; ++k) s[k] = sum[k];
  for (i64 i = lo; i < hi; ++i)
    for (int k = 0; k < K; ++k) s[k] += v[i] * x[k][i];
  for (int k = 0; k < K; ++k) sum[k] = s[k];
}
template <int K>
TURBO_INLINE void add_squares(double* const* x, i64 lo, i64 hi, double* sum) {
  double s[K];
  for (int k = 0; k < K; ++k) s[k] = sum[k];
  for (i64 i = lo; i < hi; ++i)
    for (int k = 0; k < K; ++k) s[k] += x[k][i] * x[k][i];
  for (int k = 0; k < K; ++k) sum[k] = s[k];
}
template <int K>
TURBO_INLINE void against(double* v, double by, double* const* x, i64 lo, i64 hi, double* sum) {
  for (i64 i = lo; i < hi; i += kChunk) {
    const i64 end = std::min(hi, i + kChunk);
    if (by != 0.0)
      for (i64 r = i; r < end; ++r) v[r] /= by;
    if (by != 0.0 && i == lo) v[lo] += 1.0;
    add_products<K>(v, x, i, end, sum);
  }
}

// The sums of the products of v with up to kTogether columns. v is divided by
// `by` before that and 1 added to its first number, unless `by` is 0.
TURBO_CLONES void products_with(double* v, double by, double* const* x, i64 count, i64 lo, i64 hi, double* sum) {
  switch (count) {
    case 1: return against<1>(v, by, x, lo, hi, sum);
    case 2: return against<2>(v, by, x, lo, hi, sum);
    case 3: return against<3>(v, by, x, lo, hi, sum);
    case 4: return against<4>(v, by, x, lo, hi, sum);
    case 5: return against<5>(v, by, x, lo, hi, sum);
    default: return against<6>(v, by, x, lo, hi, sum);
  }
}
void squares_of(double* const* x, i64 count, i64 n, double* sum) {
  switch (count) {
    case 1: return add_squares<1>(x, 0, n, sum);
    case 2: return add_squares<2>(x, 0, n, sum);
    case 3: return add_squares<3>(x, 0, n, sum);
    case 4: return add_squares<4>(x, 0, n, sum);
    case 5: return add_squares<5>(x, 0, n, sum);
    default: return add_squares<6>(x, 0, n, sum);
  }
}

// x[k] -= by[k] * v, and the sum of the squares of column `next` from the
// second row on, if it is one of them. Returns whether that has dwarfs.
TURBO_CLONES bool without(const double* v, const double* by, double* const* x, i64 count, i64 lo, i64 hi, i64 next, double* squares) {
  double s = 0;
  i64 dwarfs = 0;
  for (i64 i = lo; i < hi; i += kChunk) {
    const i64 end = std::min(hi, i + kChunk);
    for (i64 k = 0; k < count; ++k) {
      double* to = x[k];
      const double b = by[k];
      for (i64 r = i; r < end; ++r) to[r] -= b * v[r];
    }
    if (next < 0) continue;
    const double* of = x[next];
    const i64 from = std::max(i, lo + 1);
    for (i64 r = from; r < end; ++r) dwarfs |= static_cast<i64>(std::fabs(of[r]) <= kDwarf) & static_cast<i64>(of[r] != 0.0);
    for (i64 r = from; r < end; ++r) s += of[r] * of[r];
  }
  if (next >= 0) *squares = s;
  return dwarfs != 0;
}

class Matrix {
 public:
  Matrix(i64 m, i64 n, double* columns, int* pivots) : m_(m), n_(n), q_(columns), pivots_(pivots), g_(m), rest_(z(n)), sum_(z(n + 1)), by_(z(n + 1)), x_(z(n + 1)) {}

  void set_column(i64 j, const double* now, const double* before, double h) { slopes(now, before, h, m_, q_ + j * m_); }

  // The reflections, also of `f`: its first n numbers go to qtf. `size` gets
  // the norms of the columns, `diagonal` that of R. Householder's vectors are
  // left in the columns, with R above them.
  void reflect(const double* f, double* diagonal, double* size, double* qtf) {
    const i64 m = m_, n = n_;
    copy_numbers(f, m, g_.get());
    for (i64 k = 0; k < n; ++k) x_[z(k)] = column(k), pivots_[k] = static_cast<int>(k);
    std::fill(sum_.begin(), sum_.end(), 0.0);
    groups(n, [&](i64 lo, i64 count) { squares_of(&x_[z(lo)], count, m, &sum_[z(lo)]); });
    bool usual = true;
    for (i64 k = 0; k < n; ++k) {
      size[k] = diagonal[k] = rest_[z(k)] = is_usual(sum_[z(k)], m) && !has_dwarfs(column(k), m) ? std::sqrt(sum_[z(k)]) : norm_of_any(m, column(k));
      usual &= std::isfinite(size[k]);
    }
    if (!usual) return one_by_one(diagonal, qtf);

    double length = 0;
    bool known = false;  // whether `length` is that of the next column
    i64 best = pivot(0, diagonal);
    for (i64 j = 0; j < n; ++j) {
      exchange(j, best, diagonal);
      double* v = column(j);
      if (!known) length = j ? norm(m - j, v + j) : size[pivots_[0]];
      known = false;
      if (length == 0.0) {
        diagonal[j] = -length;
        qtf[j] = g_.get()[j];
        if (j + 1 < n) best = pivot(j + 1, diagonal);
        continue;
      }
      if (v[j] < 0.0) length = -length;
      const i64 others = n - j;  // the columns after j, and f
      for (i64 k = 0; k + 1 < others; ++k) x_[z(k)] = column(j + 1 + k);
      x_[z(others - 1)] = g_.get();
      std::fill(sum_.begin(), sum_.end(), 0.0);
      const bool apart = tasks(others) > 1;
      if (apart) divided(v + j, length, m - j, v + j), v[j] += 1.0;
      groups(others, [&](i64 lo, i64 count) { products_with(v, lo || apart ? 0.0 : length, &x_[z(lo)], count, j, m, &sum_[z(lo)]); });
      for (i64 k = 0; k < others; ++k) by_[z(k)] = sum_[z(k)] / v[j];
      // Row j is known now, and with it the choice of the next column.
      bool again = false;
      for (i64 k = j + 1; k < n; ++k) {
        const double next = column(k)[j] - by_[z(k - j - 1)] * v[j];
        if (shorter(diagonal[k], next, rest_[z(k)])) again = true, rest_[z(k)] = -1;
      }
      qtf[j] = g_.get()[j] - by_[z(others - 1)] * v[j];
      diagonal[j] = -length;
      if (j == n - 1) break;
      if (!again) best = pivot(j + 1, diagonal);
      const i64 next = again ? -1 : best - j - 1;
      double squares = 0;
      std::atomic<bool> dwarfs{false};
      groups(others, [&](i64 lo, i64 count) {
        const bool has = next >= lo && next < lo + count;
        if (without(v, &by_[z(lo)], &x_[z(lo)], count, j, m, has ? next - lo : -1, &squares)) dwarfs = true;
      });
      if (again) {
        for (i64 k = j + 1; k < n; ++k)
          if (rest_[z(k)] < 0) rest_[z(k)] = diagonal[k] = norm(m - j - 1, column(k) + j + 1);
        best = pivot(j + 1, diagonal);
      } else {
        length = is_usual(squares, m) && !dwarfs ? std::sqrt(squares) : norm_of_any(m - j - 1, column(best) + j + 1);
        known = true;
      }
    }
    for (i64 j = 0; j < n; ++j) column(j)[j] = diagonal[j];
  }

 private:
  static std::size_t z(i64 i) { return static_cast<std::size_t>(i); }
  double* column(i64 k) const { return q_ + k * m_; }

  // f(first, count) for `columns` columns, a few at a time.
  i64 tasks(i64 columns) const { return m_ >= 1 << 14 ? (columns + kTogether - 1) / kTogether : 1; }
  template <class F>
  void groups(i64 columns, F&& f) const {
    const i64 count = (columns + kTogether - 1) / kTogether;
    const auto one = [&](i64 t) { f(t * kTogether, std::min(kTogether, columns - t * kTogether)); };
    if (tasks(columns) > 1) return parallel(count, one);
    for (i64 t = 0; t < count; ++t) one(t);
  }

  i64 pivot(i64 j, const double* diagonal) const {
    i64 best = j;
    for (i64 k = j; k < n_; ++k)
      if (diagonal[k] > diagonal[best]) best = k;
    return best;
  }
  void exchange(i64 j, i64 best, double* diagonal) {
    if (best == j) return;
    std::swap_ranges(column(j), column(j) + m_, column(best));
    diagonal[best] = diagonal[j], rest_[z(best)] = rest_[z(j)];
    std::swap(pivots_[j], pivots_[best]);
  }
  // The norm of a column without its next number; whether it lost so much
  // that it has to be taken again.
  static bool shorter(double& diagonal, double next, double rest) {
    if (diagonal == 0.0) return false;
    const double share = next / diagonal;
    diagonal *= std::sqrt(std::fmax(0.0, 1.0 - share * share));
    return 0.05 * squared(diagonal / rest) <= kEps;
  }

  // The same with one column after the other, where not all numbers are finite.
  void one_by_one(double* diagonal, double* qtf) {
    const i64 m = m_, n = n_;
    double* g = g_.get();
    for (i64 j = 0; j < n; ++j) {
      exchange(j, pivot(j, diagonal), diagonal);
      double* v = column(j);
      double length = norm(m - j, v + j);
      if (length == 0.0) {
        diagonal[j] = -length;
        continue;
      }
      if (v[j] < 0.0) length = -length;
      divided(v + j, length, m - j, v + j);
      v[j] += 1.0;
      for (i64 k = j + 1; k < n; ++k) {
        double* x = column(k);
        double sum = 0.0;
        for (i64 i = j; i < m; ++i) sum += v[i] * x[i];
        const double by = sum / v[j];
        for (i64 i = j; i < m; ++i) x[i] -= by * v[i];
        if (shorter(diagonal[k], x[j], rest_[z(k)])) rest_[z(k)] = diagonal[k] = norm(m - j - 1, x + j + 1);
      }
      diagonal[j] = -length;
    }
    for (i64 j = 0; j < n; ++j) {
      double* v = column(j);
      if (v[j] != 0.0) {
        double sum = 0.0;
        for (i64 i = j; i < m; ++i) sum += v[i] * g[i];
        const double by = -sum / v[j];
        for (i64 i = j; i < m; ++i) g[i] += v[i] * by;
      }
      v[j] = diagonal[j];
      qtf[j] = g[j];
    }
  }

  i64 m_, n_;
  double* q_;
  int* pivots_;
  Held g_;
  std::vector<double> rest_, sum_, by_;
  std::vector<double*> x_;
};

// Solves R z = Q'f with the rows of a diagonal matrix below R. What is under
// the diagonal of R changes.
void solve_with(i64 n, double* r, i64 ldr, const int* pivots, const double* diag, const double* qtb, double* x, double* sdiag, double* wa) {
  for (i64 j = 0; j < n; ++j) {
    for (i64 i = j; i < n; ++i) r[i + j * ldr] = r[j + i * ldr];
    x[j] = r[j + j * ldr];
    wa[j] = qtb[j];
  }
  for (i64 j = 0; j < n; ++j) {
    const i64 l = pivots[j];
    if (diag[l] != 0.0) {
      for (i64 k = j; k < n; ++k) sdiag[k] = 0.0;
      sdiag[j] = diag[l];
      double qtbpj = 0.0;
      for (i64 k = j; k < n; ++k) {
        if (sdiag[k] == 0.0) continue;
        double& rkk = r[ldr * k + k];
        double s, c;
        if (std::fabs(rkk) < std::fabs(sdiag[k])) {
          const double cotan = rkk / sdiag[k];
          s = 0.5 / std::sqrt(0.25 + 0.25 * squared(cotan));
          c = s * cotan;
        } else {
          const double tan = sdiag[k] / rkk;
          c = 0.5 / std::sqrt(0.25 + 0.25 * squared(tan));
          s = c * tan;
        }
        rkk *= c;
        rkk += s * sdiag[k];
        const double temp = c * wa[k] + s * qtbpj;
        qtbpj = -s * wa[k] + c * qtbpj;
        wa[k] = temp;
        for (i64 i = k + 1; i < n; ++i) {
          const double turned = c * r[i + ldr * k] + s * sdiag[i];
          sdiag[i] = -s * r[i + ldr * k] + c * sdiag[i];
          r[i + ldr * k] = turned;
        }
      }
    }
    sdiag[j] = r[ldr * j + j];
    r[ldr * j + j] = x[j];
  }
  i64 full = n;
  for (i64 j = 0; j < n; ++j) {
    if (sdiag[j] == 0.0 && full == n) full = j;
    if (full < n) wa[j] = 0.0;
  }
  for (i64 j = full - 1; j >= 0; --j) {
    double sum = 0.0;
    for (i64 i = j + 1; i < full; ++i) sum += r[i + j * ldr] * wa[i];
    wa[j] = (wa[j] - sum) / sdiag[j];
  }
  for (i64 j = 0; j < n; ++j) x[pivots[j]] = wa[j];
}

// The parameter for which the step has the length delta, roughly.
void find_parameter(i64 n, double* r, i64 ldr, const int* pivots, const double* diag, const double* qtb, double delta, double& par, double* x, double* sdiag, double* wa1, double* wa2) {
  i64 full = n;
  for (i64 j = 0; j < n; ++j) {
    wa1[j] = qtb[j];
    if (r[j + j * ldr] == 0.0 && full == n) full = j;
    if (full < n) wa1[j] = 0.0;
  }
  for (i64 j = full - 1; j >= 0; --j) {
    wa1[j] /= r[j + j * ldr];
    const double temp = wa1[j];
    for (i64 i = 0; i < j; ++i) wa1[i] -= r[i + j * ldr] * temp;
  }
  for (i64 j = 0; j < n; ++j) x[pivots[j]] = wa1[j];
  for (i64 j = 0; j < n; ++j) wa2[j] = diag[j] * x[j];
  double length = norm(n, wa2), fp = length - delta;
  if (fp <= 0.1 * delta) {
    par = 0.0;
    return;
  }
  double low = 0.0;
  if (full == n) {
    for (i64 j = 0; j < n; ++j) wa1[j] = diag[pivots[j]] * (wa2[pivots[j]] / length);
    for (i64 j = 0; j < n; ++j) {
      double sum = 0.0;
      for (i64 i = 0; i < j; ++i) sum += r[i + j * ldr] * wa1[i];
      wa1[j] = (wa1[j] - sum) / r[j + j * ldr];
    }
    const double temp = norm(n, wa1);
    low = ((fp / delta) / temp) / temp;
  }
  for (i64 j = 0; j < n; ++j) {
    double sum = 0.0;
    for (i64 i = 0; i <= j; ++i) sum += r[i + j * ldr] * qtb[i];
    wa1[j] = sum / diag[pivots[j]];
  }
  const double gnorm = norm(n, wa1);
  double high = gnorm / delta;
  if (high == 0.0) high = kTiny / std::fmin(delta, 0.1);
  par = std::fmin(std::fmax(par, low), high);
  if (par == 0.0) par = gnorm / length;
  for (int round = 1;; ++round) {
    if (par == 0.0) par = std::fmax(kTiny, high * 0.001);
    const double root = std::sqrt(par);
    for (i64 j = 0; j < n; ++j) wa1[j] = root * diag[j];
    solve_with(n, r, ldr, pivots, wa1, qtb, x, sdiag, wa2);
    for (i64 j = 0; j < n; ++j) wa2[j] = diag[j] * x[j];
    length = norm(n, wa2);
    const double before = fp;
    fp = length - delta;
    if (std::fabs(fp) <= 0.1 * delta || (low == 0.0 && fp <= before && before < 0.0) || round == 10) return;
    for (i64 j = 0; j < n; ++j) wa1[j] = diag[pivots[j]] * (wa2[pivots[j]] / length);
    for (i64 j = 0; j < n; ++j) {
      wa1[j] /= sdiag[j];
      const double temp = wa1[j];
      for (i64 i = j + 1; i < n; ++i) wa1[i] -= r[i + j * ldr] * temp;
    }
    const double temp = norm(n, wa1), more = ((fp / delta) / temp) / temp;
    if (fp > 0.0) low = std::fmax(low, par);
    if (fp < 0.0) high = std::fmin(high, par);
    par = std::fmax(low, par + more);
  }
}

// The function of the user.
class Residuals {
 public:
  Residuals(object f, const py::tuple& args, object error) : f_(std::move(f)), error_(std::move(error)) {
    for (const auto& a : args) args_.push_back(py::reinterpret_borrow<object>(a));
    call_.resize(args_.size() + 2);
  }
  object operator()(const py::array& x) {
    call_[1] = x.ptr();
    for (std::size_t i = 0; i < args_.size(); ++i) call_[i + 2] = args_[i].ptr();
    PyObject* made = PyObject_Vectorcall(f_.ptr(), call_.data() + 1, (args_.size() + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr);
    if (!made) throw py::error_already_set();
    return py::reinterpret_steal<object>(made);
  }
  // The same as m numbers in a row.
  py::array_t<double> numbers(const py::array& x, i64 m) {
    object made = (*this)(x);
    if (!is_line(made)) {
      made = py::reinterpret_steal<object>(py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(made).release());
      if (!made || py::reinterpret_borrow<py::array>(made).ndim() > 1) {
        PyErr_SetString(error_.ptr(), "Result from function call is not a proper array of floats.");
        throw py::error_already_set();
      }
    }
    auto line = py::reinterpret_borrow<py::array_t<double>>(made);
    if (line.size() != m) throw py::value_error("The array returned by a function changed size between calls");
    return line;
  }
  static bool is_line(const object& x) {
    static const auto* array = new object(py::module_::import("numpy").attr("ndarray"));
    if (Py_TYPE(x.ptr()) != reinterpret_cast<PyTypeObject*>(array->ptr())) return false;
    const auto a = py::reinterpret_borrow<py::array>(x);
    return a.ndim() == 1 && is_type<double>(a) && plain(a);
  }

 private:
  object f_, error_;
  std::vector<object> args_;
  std::vector<PyObject*> call_;
};

py::array_t<double> seen_as(py::array_t<double>& owner) { return py::array_t<double>(owner.size(), owner.mutable_data(), owner); }

// lmdif. The numbers of x change in place, as do those of f, the function at x.
py::tuple least_squares(const object& function, py::array_t<double> x_array, const py::tuple& args, py::array_t<double> f_array, double ftol, double xtol, double gtol, int maxfev, double epsfcn, double factor, const object& error) {
  Residuals residuals(function, args, error);
  const i64 n = x_array.size(), m = f_array.size();
  double *x = x_array.mutable_data(), *f = f_array.mutable_data();
  py::array_t<double> fjac({n, m}), qtf_array(n), trial_array(n);
  py::array_t<int> pivots_array(n);
  double *a = fjac.mutable_data(), *qtf = qtf_array.mutable_data(), *trial = trial_array.mutable_data();
  int* pivots = pivots_array.mutable_data();
  std::vector<double> work(static_cast<std::size_t>(5 * n));
  double *diag = work.data(), *wa1 = diag + n, *wa2 = wa1 + n, *wa3 = wa2 + n, *wa4 = wa3 + n;
  int info = 0, nfev = 0;
  if (maxfev < 0) maxfev = static_cast<int>(200 * (n + 1));

  const auto put_f = [&](const py::array& from) {
    if (from.data() != f) copy_numbers(static_cast<const double*>(from.data()), m, f);
  };
  const auto solve = [&] {
    if (n <= 0 || m < n || ftol < 0.0 || xtol < 0.0 || gtol < 0.0 || maxfev <= 0 || factor <= 0.0) return;
    put_f(residuals.numbers(seen_as(x_array), m));
    nfev = 1;
    double fnorm = norm(m, f), par = 0.0, delta = 0.0, xnorm = 0.0;
    const double eps = std::sqrt(std::fmax(epsfcn, kEps));
    Matrix matrix(m, n, a, pivots);
    for (int round = 1;;) {
      for (i64 j = 0; j < n; ++j) {
        const double before = x[j];
        double h = eps * std::fabs(before);
        if (h == 0.0) h = eps;
        x[j] = before + h;
        const auto now = residuals.numbers(seen_as(x_array), m);
        x[j] = before;
        matrix.set_column(j, now.data(), f, h);
      }
      nfev += static_cast<int>(n);
      matrix.reflect(f, wa1, wa2, qtf);
      if (round == 1) {
        for (i64 j = 0; j < n; ++j) diag[j] = wa2[j] == 0.0 ? 1.0 : wa2[j];
        for (i64 j = 0; j < n; ++j) wa3[j] = diag[j] * x[j];
        xnorm = norm(n, wa3);
        delta = factor * xnorm;
        if (delta == 0.0) delta = factor;
      }
      double gnorm = 0.0;
      if (fnorm != 0.0)
        for (i64 j = 0; j < n; ++j)
          if (const double size = wa2[pivots[j]]; size != 0.0) {
            double sum = 0.0;
            for (i64 i = 0; i <= j; ++i) sum += a[i + m * j] * (qtf[i] / fnorm);
            gnorm = std::fmax(gnorm, std::fabs(sum / size));
          }
      if (gnorm <= gtol) info = 4;
      if (info != 0) return;
      for (i64 j = 0; j < n; ++j) diag[j] = std::fmax(diag[j], wa2[j]);

      double ratio;
      do {
        find_parameter(n, a, m, pivots, diag, qtf, delta, par, wa1, wa2, wa3, wa4);
        for (i64 j = 0; j < n; ++j) {
          wa1[j] = -wa1[j];
          trial[j] = x[j] + wa1[j];
          wa3[j] = diag[j] * wa1[j];
        }
        const double pnorm = norm(n, wa3);
        if (round == 1) delta = std::fmin(delta, pnorm);
        const auto now = residuals.numbers(seen_as(trial_array), m);
        ++nfev;
        const double fnorm1 = norm(m, now.data());
        const double actred = 0.1 * fnorm1 < fnorm ? 1.0 - squared(fnorm1 / fnorm) : -1.0;
        for (i64 j = 0; j < n; ++j) {
          wa3[j] = 0.0;
          const double temp = wa1[pivots[j]];
          for (i64 i = 0; i <= j; ++i) wa3[i] += a[i + m * j] * temp;
        }
        const double temp1 = norm(n, wa3) / fnorm, temp2 = (std::sqrt(par) * pnorm) / fnorm;
        const double prered = temp1 * temp1 + temp2 * temp2 / 0.5, dirder = -(temp1 * temp1 + temp2 * temp2);
        ratio = prered != 0.0 ? actred / prered : 0.0;
        if (ratio <= 0.25) {
          double temp = actred < 0.0 ? (0.5 * dirder) / (dirder + 0.5 * actred) : 0.5;
          if (0.1 * fnorm1 >= fnorm || temp < 0.1) temp = 0.1;
          delta = temp * std::fmin(delta, pnorm / 0.1);
          par /= temp;
        } else if (par == 0.0 || ratio >= 0.75) {
          delta = pnorm / 0.5;
          par *= 0.5;
        }
        if (ratio >= 0.0001) {
          for (i64 j = 0; j < n; ++j) x[j] = trial[j], wa2[j] = diag[j] * x[j];
          put_f(now);
          xnorm = norm(n, wa2);
          fnorm = fnorm1;
          ++round;
        }
        const bool settled = std::fabs(actred) <= ftol && prered <= ftol && 0.5 * ratio <= 1.0;
        if (settled) info = 1;
        if (delta <= xtol * xnorm) info = settled ? 3 : 2;
        if (info != 0) return;
        if (nfev >= maxfev) info = 5;
        if (std::fabs(actred) <= kEps && prered <= kEps && 0.5 * ratio <= 1.0) info = 6;
        if (delta <= kEps * xnorm) info = 7;
        if (gnorm <= kEps) info = 8;
        if (info != 0) return;
      } while (ratio < 0.0001);
    }
  };
  solve();
  return py::make_tuple(nfev, fjac, pivots_array, qtf_array, info);
}

}  // namespace

void add_fit(py::module_& m) {
  m.def("least_squares", &least_squares);
  m.def("is_line", [](const object& x) { return Residuals::is_line(x) && py::reinterpret_borrow<py::array>(x).writeable(); });
}

}  // namespace turbosci
