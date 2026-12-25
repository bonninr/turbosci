// The one-sided distribution of Smirnov, as in xsf (cephes/kolmogorov.h): a sum
// of terms in twice the precision of double. The terms are computed on all
// cores and added in scipy's order.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <vector>

#include "clones.h"
#include "image_loops.h"
#include "lines.h"
#include "pool.h"

namespace turbosci {
namespace {

// ---- Numbers of twice the precision, after the QD library ---------------------

struct Double {
  double hi, lo;
};

TURBO_INLINE Double quick_sum(double a, double b) {
  const double s = a + b;
  return {s, b - (s - a)};
}
TURBO_INLINE Double sum_of(double a, double b) {
  const double s = a + b, c = s - a, d = b - c, e = s - c;
  return {s, (a - e) + d};
}
TURBO_INLINE Double product_of(double a, double b) {
  const double p = a * b;
  return {p, std::fma(a, b, -p)};
}
TURBO_INLINE Double operator-(const Double& x) { return {-x.hi, -x.lo}; }
TURBO_INLINE Double operator+(const Double& a, const Double& b) {
  Double s = sum_of(a.hi, b.hi);
  const Double t = sum_of(a.lo, b.lo);
  s = quick_sum(s.hi, s.lo + t.hi);
  return quick_sum(s.hi, s.lo + t.lo);
}
TURBO_INLINE Double operator+(const Double& a, double b) {
  const Double s = sum_of(a.hi, b);
  return quick_sum(s.hi, s.lo + a.lo);
}
TURBO_INLINE Double operator-(const Double& a, const Double& b) { return a + (-b); }
TURBO_INLINE Double operator-(const Double& a, double b) {
  const Double s = sum_of(a.hi, -b);
  return quick_sum(s.hi, s.lo + a.lo);
}
TURBO_INLINE Double operator*(const Double& a, const Double& b) {
  const Double p = product_of(a.hi, b.hi);
  return quick_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}
TURBO_INLINE Double operator*(const Double& a, double b) {
  const Double p = product_of(a.hi, b), q = product_of(a.lo, b);
  return quick_sum(p.hi, q.lo + q.hi + p.lo);
}
TURBO_INLINE Double operator/(const Double& a, const Double& b) {
  const double q1 = a.hi / b.hi;
  Double r = a - b * q1;
  const double q2 = r.hi / b.hi;
  r = r - b * q2;
  const double q3 = r.hi / b.hi;
  return quick_sum(q1, q2) + q3;
}
TURBO_INLINE Double operator/(const Double& a, double b) { return a / Double{b, 0.0}; }

// Parts of a number between 1/2 and 1 and a power of two, for numbers far from
// the ends of the range; `sure` is false for others.
TURBO_INLINE Double split(const Double& a, int* power, bool& sure) {
  double man = std::frexp(a.hi, power), low = std::ldexp(a.lo, -*power);
  if (std::fabs(man) == 0.5 && man * low < 0) man *= 2, low *= 2, --*power;
  sure &= std::isfinite(a.hi);
  return {man, low};
}

// ---- The terms -----------------------------------------------------------------

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && defined(__gnu_linux__)
#define TURBO_FUSED __attribute__((target_clones("fma", "default")))
#else
#define TURBO_FUSED
#endif

constexpr double kLog2 = 0.693147180559945309417232121458176568;
constexpr int kMostPower = 960;

struct Scaled {  // of a power of two, with 1/2 <= part < 1
  Double part;
  int power = 0;
};

// a^m, for a whose low part hardly counts. `sure` is false where it does.
TURBO_INLINE Double simple_power(const Double& a, int m, bool& sure) {
  if (m == 0) return {1.0, 0.0};
  const double whole = std::pow(a.hi, m), more = m * (a.lo / a.hi);
  sure &= std::fabs(more) <= 1e-8;
  return Double{whole, 0.0} + whole * more;
}

// a^m for m >= 0, in as many steps as its size asks for: up to kSteps.
constexpr int kSteps = 2;
template <int kDepth = 0>
TURBO_INLINE Scaled power(const Double& a, int m, bool& sure) {
  Scaled out;
  if (m == 0) return {{1.0, 0.0}, 0};
  int of_a = 0;
  const Double y = split(a, &of_a, sure);
  if (m == 1) return {y, of_a};
  int most = kMostPower;
  if (m * (y.hi - 1) / y.hi < -kMostPower * kLog2) {
    const double log2 = std::log(y.hi) / kLog2;
    if (m * log2 <= -kMostPower) {
      const double x = -kMostPower / log2 + 1, low = std::ldexp(x, 1 - std::numeric_limits<double>::digits), next = std::fabs(low + x);
      most = static_cast<int>((next == 0 ? std::fabs(x) : next) / 2);
    }
  }
  if (m <= most) {
    out.part = split(simple_power(y, m, sure), &out.power, sure);
    out.power += m * of_a;
    return out;
  }
  if constexpr (kDepth < kSteps) {
    if (most > 0) {
      const int q = m / most, r = m % most;
      const Scaled rest = power<kDepth + 1>(y, r, sure), step = power<kDepth + 1>(y, most, sure);
      Scaled many = power<kDepth + 1>(step.part, q, sure);
      out.part = split(rest.part * many.part, &out.power, sure);
      many.power += step.power * q;
      out.power += many.power + rest.power;
      out.power += m * of_a;
      return out;
    }
  }
  sure = false;
  return out;
}

// Term v: binomial(n, v) (1 - x - v/n)^(n - v) (x + v/n)^(v - 1)
TURBO_FUSED bool terms(int n, double x, const Scaled* binomials, int lo, int hi, Double* out) {
  bool sure = true;
  for (int v = lo; v < hi; ++v) {
    const Scaled& c = binomials[v - lo];
    const Scaled two = power(Double{static_cast<double>(n - v), 0.0} / static_cast<double>(n) - x, n - v, sure);
    const Scaled one = power(Double{static_cast<double>(v), 0.0} / static_cast<double>(n) + x, v - 1, sure);
    const Double part = one.part * two.part * c.part;
    const int by = c.power + one.power + two.power;
    out[v - lo] = {std::ldexp(part.hi, by), std::ldexp(part.lo, by)};
  }
  return sure;
}

// binomial(n, v) for v = lo ... hi - 1, from that for lo in `next`, which
// becomes that for hi.
TURBO_FUSED bool binomials(int n, int lo, int hi, Scaled& next, Scaled* out) {
  bool sure = true;
  for (int v = lo; v < hi; ++v) {
    out[v - lo] = next;
    int more = 0;
    next.part = split(next.part * (Double{static_cast<double>(n - v), 0.0} / (v + 1.0)), &more, sure);
    next.power += more;
  }
  return sure;
}

// The first term, which is that of v = 0, and the sum times x.
TURBO_FUSED Double first(int n, double x, bool& sure) {
  const Double base = (Double{1.0, 0.0} + -x) / (Double{1.0, 0.0} + 0.0);
  return simple_power(base, n, sure) / x;
}
TURBO_FUSED double total(const Double& sum, double x) { return (sum * x).hi; }
TURBO_FUSED Double added(const Double& a, const Double& b) { return a + b; }

// The whole part of n x and what is left of it.
TURBO_FUSED int whole_part(int n, double x, double* left) {
  const Double nx = Double{x, 0.0} * static_cast<double>(n);
  double hi = std::floor(nx.hi), lo = 0.0;
  if (hi == nx.hi) {
    const Double both = quick_sum(hi, std::floor(nx.lo));
    hi = both.hi, lo = both.lo;
  }
  *left = (nx - Double{hi, lo}).hi;
  int whole = static_cast<int>(hi);
  if (*left == 1) ++whole, *left = 0;
  return whole;
}

// P(D+ >= x) for n points, or NaN if left undone: for few points, and for x
// where scipy has a formula without a long sum.
double smirnov(double points, double x) {
  constexpr double kNone = std::numeric_limits<double>::quiet_NaN();
  if (!(points >= 200 && points <= 1e6 && points == std::floor(points) && x > 0 && x < 1)) return kNone;
  const int n = static_cast<int>(points);
  double left = 0;
  const int whole = whole_part(n, x, &left);
  if (whole == 0 || (whole == 1 && left == 0) || whole >= n - 1 || -2 * n * x * x < -700) return kNone;
  const int above = left == 0 ? whole : whole + 1;  // terms of the other sum
  if (above <= 3) return kNone;
  const int count = n - whole;

  bool sure = true;
  Double sum = Double{0.0, 0.0};
  sum = added(sum, first(n, x, sure));
  Scaled next{{1.0, 0.0}, 0}, unused;
  sure &= binomials(n, 0, 1, next, &unused);
  std::vector<Scaled> binomial;
  std::vector<Double> term;
  for (int lo = 1, size = 1 << 10; lo < count && sure; lo += size, size = std::min(2 * size, 1 << 14)) {
    const int hi = std::min(count, lo + size);
    binomial.resize(static_cast<std::size_t>(hi - lo)), term.resize(binomial.size());
    sure &= binomials(n, lo, hi, next, binomial.data());
    std::atomic<bool> good{true};
    ranges(hi - lo, parts(hi - lo, hi - lo, 32), [&](i64 from, i64 to) {
      if (!terms(n, x, binomial.data() + from, lo + static_cast<int>(from), lo + static_cast<int>(to), term.data() + from)) good = false;
    });
    sure &= good;
    for (int v = lo; v < hi; ++v) {
      const Double& a = term[static_cast<std::size_t>(v - lo)];
      if (std::isfinite(a.hi) && (a.hi != 0.0 || a.lo != 0.0)) sum = added(sum, a);
      if (a.hi != 0.0 || a.lo != 0.0) {
        if (4 * (count - v) * std::fabs(a.hi) < std::numeric_limits<double>::epsilon() * sum.hi && v != count - 1) {
          lo = count;
          break;
        }
      } else if (v > n / 2) {
        lo = count;
        break;
      }
    }
  }
  if (!sure || !std::isfinite(sum.hi)) return kNone;
  return std::clamp(total(sum, x), 0.0, 1.0);
}

}  // namespace

void add_smirnov(py::module_& m) {
  m.def("smirnov", [](double n, double x) {
    const py::gil_scoped_release free;
    return smirnov(n, x);
  });
}

}  // namespace turbosci
