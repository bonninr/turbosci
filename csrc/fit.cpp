// Least squares after Levenberg and Marquardt, as in MINPACK (lmdif), for a
// function in Python: the same steps in the same order, so the same bits. With
// many equations the columns of the matrix lie side by side, and sums that run
// from the first equation to the last are taken for all of them at once.
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "held.h"
#include "lines.h"

namespace turbosci {
namespace {

using py::object;

constexpr double kEps = 2.220446049250313e-16, kTiny = 2.2250738585072014e-308;
constexpr i64 kWide = 8;       // columns side by side
constexpr i64 kChunk = 512;    // equations worked on at a time
constexpr i64 kFewRows = 200;  // equations up to which columns stay as they are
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
  if (n <= kFewRows) return norm_of_any(n, x);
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
class Matrix {
 public:
  Matrix(i64 m, i64 n, double* columns, int* pivots) : m_(m), n_(n), q_(columns), pivots_(pivots), dwarfs_(z(n), 0) {
    if (m > kFewRows) wide_.emplace(panels() * kWide * m);
  }

  void set_column(i64 j, const double* now, const double* before, double h) {
    if (!wide_) return slopes(now, before, h, m_, q_ + j * m_);
    dwarfs_[z(j)] = 0;
    alignas(64) double part[kChunk];
    for (i64 lo = 0; lo < m_; lo += kChunk) {
      const i64 count = std::min(kChunk, m_ - lo);
      slopes(now + lo, before + lo, h, count, part);
      dwarfs_[z(j)] |= has_dwarfs(part, count);
      double* to = row(j / kWide, lo) + j % kWide;
      for (i64 i = 0; i < count; ++i) to[i * kWide] = part[i];
    }
  }

  // The reflections, also of `f`: its first n numbers go to qtf. `size` gets
  // the norms of the columns, `diagonal` that of R. Householder's vectors are
  // left in the columns, with R above them.
  void reflect(const double* f, double* diagonal, double* size, double* qtf) {
    if (wide_ && reflect_wide(f, diagonal, size, qtf)) return;
    if (wide_)
      for (i64 j = 0; j < n_; ++j)
        for (i64 i = 0; i < m_; ++i) q_[j * m_ + i] = row(j / kWide, i)[j % kWide];
    reflect_plain(f, diagonal, size, qtf);
  }

 private:
  static std::size_t z(i64 i) { return static_cast<std::size_t>(i); }
  i64 panels() const { return n_ / kWide + 1; }  // f is column n
  double* row(i64 panel, i64 i) { return wide_->get() + (panel * m_ + i) * kWide; }

  void reflect_plain(const double* f, double* diagonal, double* size, double* qtf) {
    std::vector<double> rest(z(n_)), g(f, f + m_);
    double* a = q_;
    const i64 m = m_, n = n_;
    for (i64 j = 0; j < n; ++j) size[j] = diagonal[j] = rest[z(j)] = norm(m, a + j * m), pivots_[j] = static_cast<int>(j);
    for (i64 j = 0; j < n; ++j) {
      const i64 best = pivot(j, diagonal, [&](i64 k) { return k; });
      if (best != j) {
        std::swap_ranges(a + j * m, a + (j + 1) * m, a + best * m);
        diagonal[best] = diagonal[j], rest[z(best)] = rest[z(j)];
        std::swap(pivots_[j], pivots_[best]);
      }
      double* v = a + j * m;
      double length = norm(m - j, v + j);
      if (length == 0.0) {
        diagonal[j] = -length;
        continue;
      }
      if (v[j] < 0.0) length = -length;
      divided(v + j, length, m - j, v + j);
      v[j] += 1.0;
      for (i64 k = j + 1; k < n; ++k) {
        double* x = a + k * m;
        double sum = 0.0;
        for (i64 i = j; i < m; ++i) sum += v[i] * x[i];
        const double by = sum / v[j];
        for (i64 i = j; i < m; ++i) x[i] -= by * v[i];
        if (shorter(diagonal[k], x[j], rest[z(k)])) rest[z(k)] = diagonal[k] = norm(m - j - 1, x + j + 1);
      }
      diagonal[j] = -length;
    }
    for (i64 j = 0; j < n; ++j) {
      double* v = a + j * m;
      if (v[j] != 0.0) {
        double sum = 0.0;
        for (i64 i = j; i < m; ++i) sum += v[i] * g[z(i)];
        const double by = -sum / v[j];
        for (i64 i = j; i < m; ++i) g[z(i)] += v[i] * by;
      }
      v[j] = diagonal[j];
      qtf[j] = g[z(j)];
    }
  }

  template <class At>
  i64 pivot(i64 j, const double* diagonal, At&& at) const {
    i64 best = j;
    for (i64 k = j; k < n_; ++k)
      if (diagonal[at(k)] > diagonal[at(best)]) best = k;
    return best;
  }
  // The norm of a column without its next number; whether it lost so much
  // that it has to be taken again.
  static bool shorter(double& diagonal, double next, double rest) {
    if (diagonal == 0.0) return false;
    const double share = next / diagonal;
    diagonal *= std::sqrt(std::fmax(0.0, 1.0 - share * share));
    return 0.05 * squared(diagonal / rest) <= kEps;
  }

  // The same with the columns side by side, by their numbers before any
  // exchange. False if there are numbers that are not finite; the columns are
  // as before then.
  bool reflect_wide(const double* f, double* diagonal, double* size, double* qtf) {
    const auto& loop = loops();
    const i64 m = m_, n = n_, count = panels();
    const i64 threads = m >= 1 << 14 ? count : 1;
    const auto each = [&](auto&& job) {
      if (threads > 1) return parallel(count, job);
      for (i64 p = 0; p < count; ++p) job(p);
    };
    for (i64 i = 0; i < m; ++i) row(n / kWide, i)[n % kWide] = f[i];
    std::vector<double> sum(z(count * kWide)), by(z(count * kWide)), rest(z(n)), size_now(z(n)), triangle(z(n * n));
    for (i64 k = n + 1; k < count * kWide; ++k)
      for (i64 i = 0; i < m; ++i) row(k / kWide, i)[k % kWide] = 0;
    each([&](i64 p) { loop.squares(row(p, 0), m, &sum[z(p * kWide)]); });
    for (i64 k = 0; k < n; ++k) {
      size[k] = is_usual(sum[z(k)], m) && !dwarfs_[z(k)] ? std::sqrt(sum[z(k)]) : norm_of_any(m, row(k / kWide, 0) + k % kWide, kWide);
      if (!std::isfinite(size[k])) return false;
      size_now[z(k)] = rest[z(k)] = size[k], pivots_[k] = static_cast<int>(k);
    }
    const auto column = [&](i64 k) { return static_cast<i64>(pivots_[k]); };
    const auto take = [&](i64 k, i64 from, double* to) {
      const double* x = row(k / kWide, 0) + k % kWide;
      for (i64 i = from; i < m; ++i) to[i] = x[i * kWide];
    };

    bool taken = false;  // whether the next column is in its place, with `length`
    double length = 0;
    i64 best = pivot(0, size_now.data(), column);
    for (i64 j = 0; j < n; ++j) {
      std::swap(pivots_[j], pivots_[best]);
      const i64 own = column(j);
      double* v = q_ + j * m;
      if (!taken) take(own, j, v), length = j ? norm(m - j, v + j) : size[own];
      taken = false;
      if (length == 0.0) {
        diagonal[j] = -length;
        for (i64 k = j; k < n; ++k) triangle[z(column(k) * n + j)] = row(column(k) / kWide, j)[column(k) % kWide];
        qtf[j] = row(n / kWide, j)[n % kWide];
        best = j + 1 < n ? pivot(j + 1, size_now.data(), column) : 0;
        continue;
      }
      if (v[j] < 0.0) length = -length;
      std::fill(sum.begin(), sum.end(), 0.0);
      if (threads > 1) divided(v + j, length, m - j, v + j), v[j] += 1.0;
      each([&](i64 p) {
        for (i64 lo = j; lo < m; lo += kChunk) {
          const i64 rows = std::min(kChunk, m - lo);
          if (threads == 1 && p == 0) {
            divided(v + lo, length, rows, v + lo);
            if (lo == j) v[j] += 1.0;
          }
          loop.against(v + lo, row(p, lo), rows, &sum[z(p * kWide)]);
        }
      });
      for (std::size_t k = 0; k < sum.size(); ++k) by[k] = sum[k] / v[j];
      // Row j is ready, and with it the choice of the next column.
      bool again = false;
      const auto after = [&](i64 k) { return row(k / kWide, j)[k % kWide] - by[z(k)] * v[j]; };
      for (i64 k = j + 1; k < n; ++k) {
        const i64 c = column(k);
        const double next = after(c);
        triangle[z(c * n + j)] = next;
        if (shorter(size_now[z(c)], next, rest[z(c)])) again = true, rest[z(c)] = -1;
      }
      qtf[j] = after(n);
      diagonal[j] = -length;
      if (j == n - 1) break;
      if (!again) best = pivot(j + 1, size_now.data(), column);
      const i64 following = again ? -1 : column(best);
      double squares = 0;
      std::vector<char> small(z(count), 0);
      each([&](i64 p) {
        const bool has = following >= 0 && following / kWide == p;
        double spare[kChunk], lost = 0;
        for (i64 lo = j; lo < m; lo += kChunk) {
          const i64 rows = std::min(kChunk, m - lo);
          double* line = has ? q_ + (j + 1) * m + lo : spare;
          // Row j itself is not part of the next column.
          const i64 skip = lo == j;
          if (skip) loop.without(v + lo, &by[z(p * kWide)], row(p, lo), 1, 0, line, &lost);
          loop.without(v + lo + skip, &by[z(p * kWide)], row(p, lo + skip), rows - skip, has ? following % kWide : 0, line + skip, has ? &squares : &lost);
          if (has) small[z(p)] |= has_dwarfs(line + skip, rows - skip);
        }
      });
      if (again) {
        std::vector<double> x(z(m));
        for (i64 k = j + 1; k < n; ++k)
          if (rest[z(column(k))] < 0) {
            take(column(k), j + 1, x.data());
            rest[z(column(k))] = size_now[z(column(k))] = norm(m - j - 1, x.data() + j + 1);
          }
        best = pivot(j + 1, size_now.data(), column);
      } else {
        const double* line = q_ + (j + 1) * m + j + 1;
        length = is_usual(squares, m) && !small[z(following / kWide)] ? std::sqrt(squares) : norm_of_any(m - j - 1, line);
        taken = true;
      }
    }
    for (i64 j = 0; j < n; ++j) {
      for (i64 i = 0; i < j; ++i) q_[j * m + i] = triangle[z(column(j) * n + i)];
      q_[j * m + j] = diagonal[j];
    }
    return true;
  }

  i64 m_, n_;
  double* q_;
  int* pivots_;
  std::vector<char> dwarfs_;
  std::optional<Held> wide_;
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
