// The studentized range: the integrals of scipy.stats' functions of
// _stats.pyx, over the standard deviation from 0 on and over all places, by
// the steps of QUADPACK's QAGI for each (see NOTICE). The points of the outer
// integral, of all ranges asked for, are worked out side by side.
#include <atomic>
#include <cmath>
#include <vector>

#include "arrays.h"
#include "held.h"
#include "lines.h"

namespace turbosci {
namespace {

constexpr double kTiny = 2.2250738585072014e-308, kHuge = 1.7976931348623157e+308, kEps = 2.220446049250313e-016;
constexpr int kMost = 50;  // scipy's limit on the parts of a range
constexpr int kPoints = 15;
constexpr double kAt[8] = {0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                           0.586087235467691130294144838258730, 0.405845151377397166906606412076961, 0.207784955007898467600689403773245, 0.0};
constexpr double kWeight[8] = {0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                               0.169004726639267902826583426598550, 0.190350578064785409913256402421014, 0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
constexpr double kGauss[8] = {0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780, 0.0, 0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327};

struct Part {
  double result, error, size, spread;
};

// The places of a part of (0, 1): its middle, then those beside it in pairs.
void places(double a, double b, double* at) {
  const double middle = 0.5 * (a + b), half = 0.5 * (b - a);
  at[0] = middle;
  for (int j = 0; j < 7; ++j) {
    const double apart = half * kAt[j];
    at[1 + 2 * j] = middle - apart;
    at[2 + 2 * j] = middle + apart;
  }
}
// Its integral, from the values there.
Part rule(double a, double b, const double* at, const double* value) {
  double v[kPoints];
  for (int k = 0; k < kPoints; ++k) v[k] = (value[k] / at[k]) / at[k];
  const double half = 0.5 * (b - a);
  double gauss = v[0] * kGauss[7], kronrod = v[0] * kWeight[7];
  Part p;
  p.size = std::fabs(kronrod);
  for (int j = 0; j < 7; ++j) {
    const double x = v[1 + 2 * j], y = v[2 + 2 * j], sum = x + y;
    gauss = gauss + kGauss[j] * sum;
    kronrod = kronrod + kWeight[j] * sum;
    p.size = p.size + kWeight[j] * (std::fabs(x) + std::fabs(y));
  }
  const double mean = kronrod * 0.5;
  p.spread = kWeight[7] * std::fabs(v[0] - mean);
  for (int j = 0; j < 7; ++j) p.spread = p.spread + kWeight[j] * (std::fabs(v[1 + 2 * j] - mean) + std::fabs(v[2 + 2 * j] - mean));
  p.result = kronrod * half;
  p.size = p.size * half;
  p.spread = p.spread * half;
  p.error = std::fabs((kronrod - gauss) * half);
  if (p.spread != 0.0 && p.error != 0.0) p.error = p.spread * std::fmin(1.0, std::pow(200.0 * p.error / p.spread, 1.5));
  if (p.size > kTiny / (50.0 * kEps)) p.error = std::fmax(kEps * 50.0 * p.size, p.error);
  return p;
}

// One integral, step by step: `asked` parts lo[i]..hi[i] are to be given to
// take(), as long as it says so. failed() where QUADPACK has a warning.
class Integral {
 public:
  double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0};
  int asked = 1;

  bool failed() const { return failed_; }
  double result() const { return result_; }

  bool take(const Part* got) {
    if (!parts_) return first(got[0]);
    const double both = got[0].result + got[1].result, error = got[0].error + got[1].error;
    const double last = most_error_;
    errors_ = errors_ + error - most_error_;
    area_ = area_ + both - value_[most_];
    if (got[0].spread != got[0].error && got[1].spread != got[1].error) {
      if (!((std::fabs(value_[most_] - both) > 1.0e-5 * std::fabs(both)) || (error < 0.99 * most_error_))) ++(extrapolating_ ? round2_ : round1_);
      if (parts_ > 9 && error > most_error_) ++round3_;
    }
    const int k = parts_;
    const double bound = std::fmax(kAbsolute, kRelative * std::fabs(area_));
    if (round1_ + round2_ >= 10 || round3_ >= 20 || k + 1 == kMost) return fail();
    if (round2_ >= 5) stuck_ = true;
    if (std::fmax(std::fabs(lo[0]), std::fabs(hi[1])) <= (1.0 + 100.0 * kEps) * (std::fabs(lo[1]) + 1000.0 * kTiny)) return fail();
    const int up = got[1].error > got[0].error ? 1 : 0;  // the one in the old place
    put(most_, up, got[up]);
    put(k, 1 - up, got[1 - up]);
    ++parts_;
    sort();
    if (errors_ <= bound) return finish(true);
    if (k == 1) {
      small_ = 0.375;
      large_error_ = errors_;
      test_ = bound;
      table_[1] = area_;
      return ask();
    }
    if (no_more_) return ask();
    large_error_ = large_error_ - last;
    if (std::fabs(hi[0] - lo[0]) > small_) large_error_ = large_error_ + error;
    if (!extrapolating_) {
      if (to_[most_] - from_[most_] > small_) return ask();
      extrapolating_ = true;
      rank_ = 1;
    }
    if (!stuck_ && !(large_error_ <= test_)) {
      const int end = parts_ > 2 + kMost / 2 ? kMost + 3 - parts_ : parts_;
      for (int j = rank_; j < end; ++j) {
        most_ = order_[rank_];
        most_error_ = error_[most_];
        if (std::fabs(to_[most_] - from_[most_]) > small_) return ask();
        ++rank_;
      }
    }
    ++count_;
    table_[count_] = area_;
    double guess, guess_error;
    epsilon(guess, guess_error);
    ++same_;
    if (same_ > 5 && best_error_ < 1.0e-3 * errors_) return fail();
    if (!(guess_error >= best_error_)) {
      same_ = 0;
      best_error_ = guess_error;
      result_ = guess;
      test_ = std::fmax(kAbsolute, kRelative * std::fabs(guess));
      if (best_error_ <= test_) return finish(false);
    }
    if (count_ == 0) no_more_ = true;
    most_ = order_[0];
    most_error_ = error_[most_];
    rank_ = 0;
    extrapolating_ = false;
    small_ = small_ * 0.5;
    large_error_ = errors_;
    return ask();
  }

 private:
  static constexpr double kAbsolute = 1e-11, kRelative = 1e-12;

  bool fail() {
    failed_ = true;
    return false;
  }
  bool ask() {
    lo[0] = from_[most_];
    hi[0] = lo[1] = 0.5 * (from_[most_] + to_[most_]);
    hi[1] = to_[most_];
    asked = 2;
    return true;
  }
  void put(int place, int which, const Part& p) {
    from_[place] = lo[which], to_[place] = hi[which];
    value_[place] = p.result, error_[place] = p.error;
  }
  bool first(const Part& p) {
    parts_ = 1;
    put(0, 0, p);
    order_[0] = 0;
    result_ = p.result;
    const double size = std::fabs(p.result), bound = std::fmax(kAbsolute, kRelative * size);
    if (p.error <= 100.0 * kEps * p.size && p.error > bound) return fail();
    if ((p.error <= bound && p.error != p.spread) || p.error == 0.0) return false;
    table_[0] = p.result;
    most_error_ = p.error, area_ = p.result, errors_ = p.error, best_error_ = kHuge;
    all_size_ = p.size;
    one_sign_ = size > (1.0 - 50.0 * kEps) * p.size;
    return ask();
  }
  // The end of the steps. `sum`: the parts are what counts.
  bool finish(bool sum) {
    if (sum || best_error_ == kHuge) {
      result_ = 0.0;
      for (int k = 0; k < parts_; ++k) result_ = result_ + value_[k];
      return false;
    }
    if (stuck_) return fail();
    if (!one_sign_ && std::fmax(std::fabs(result_), std::fabs(area_)) <= all_size_ * 0.01) return false;
    if (0.01 > result_ / area_ || result_ / area_ > 100.0 || errors_ > std::fabs(area_)) return fail();
    return false;
  }
  // The parts by their errors, the largest first, as far as they matter.
  void sort() {
    if (parts_ <= 2) {
      order_[0] = 0, order_[1] = 1;
    } else {
      const double top = error_[most_], low = error_[parts_ - 1];
      while (rank_ > 0 && top > error_[order_[rank_ - 1]]) {
        order_[rank_] = order_[rank_ - 1];
        --rank_;
      }
      const int end = parts_ > kMost / 2 + 2 ? kMost - parts_ + 2 : parts_ - 1, before = end - 1;
      int i = rank_ + 1;
      for (; i <= before && !(top >= error_[order_[i]]); ++i) order_[i - 1] = order_[i];
      if (i > before) {
        order_[before] = most_;
        order_[end] = parts_ - 1;
      } else {
        order_[i - 1] = most_;
        int k = before;
        for (int j = i; j <= before && !(low < error_[order_[k]]); ++j, --k) order_[k + 1] = order_[k];
        if (low < error_[order_[k]]) order_[k + 1] = parts_ - 1;
        else order_[i] = parts_ - 1;
      }
    }
    most_ = order_[rank_];
    most_error_ = error_[most_];
  }
  // Wynn's epsilon algorithm: the limit of the areas so far, and its error.
  void epsilon(double& result, double& error) {
    double* t = table_;
    const int start = count_;
    ++calls_;
    error = kHuge;
    result = t[count_];
    if (count_ < 2) {
      error = std::fmax(error, 5.0 * kEps * std::fabs(result));
      return;
    }
    t[count_ + 2] = t[count_];
    const int fresh = count_ / 2;
    t[count_] = kHuge;
    int k = count_;
    for (int i = 0; i < fresh; ++i) {
      double next = t[k + 2];
      const double e0 = t[k - 2], e1 = t[k - 1], e2 = next, size1 = std::fabs(e1);
      const double d2 = e2 - e1, err2 = std::fabs(d2), tol2 = std::fmax(std::fabs(e2), size1) * kEps;
      const double d3 = e1 - e0, err3 = std::fabs(d3), tol3 = std::fmax(size1, std::fabs(e0)) * kEps;
      if (!(err2 > tol2 || err3 > tol3)) {
        result = next;
        error = std::fmax(err2 + err3, 5.0 * kEps * std::fabs(result));
        return;
      }
      const double e3 = t[k];
      t[k] = e1;
      const double d1 = e1 - e3, err1 = std::fabs(d1), tol1 = std::fmax(size1, std::fabs(e3)) * kEps;
      if (err1 <= tol1 || err2 <= tol2 || err3 <= tol3) {
        count_ = i + i;
        break;
      }
      const double ss = 1.0 / d1 + 1.0 / d2 - 1.0 / d3;
      if (!(std::fabs(ss * e1) > 1e-4)) {
        count_ = i + i;
        break;
      }
      next = e1 + 1.0 / ss;
      t[k] = next;
      k -= 2;
      const double off = err2 + std::fabs(next - e2) + err3;
      if (!(off > error)) error = off, result = next;
    }
    if (count_ == 49) count_ = 48;
    const int odd = start % 2;
    for (int i = 0; i <= fresh; ++i) t[2 * i + odd] = t[2 * i + 2 + odd];
    if (count_ != start)
      for (int i = 0; i <= count_; ++i) t[i] = t[start - count_ + i];
    if (calls_ < 4) {
      last_[calls_ - 1] = result;
      error = kHuge;
    } else {
      error = std::fabs(result - last_[2]) + std::fabs(result - last_[1]) + std::fabs(result - last_[0]);
      last_[0] = last_[1], last_[1] = last_[2], last_[2] = result;
    }
    error = std::fmax(error, 5.0 * kEps * std::fabs(result));
  }

  double from_[kMost], to_[kMost], value_[kMost], error_[kMost], table_[54] = {}, last_[3] = {};
  int order_[kMost + 1] = {};
  int parts_ = 0, most_ = 0, rank_ = 0, count_ = 1, calls_ = 0, same_ = 0, round1_ = 0, round2_ = 0, round3_ = 0;
  double most_error_ = 0, area_ = 0, errors_ = 0, best_error_ = 0, large_error_ = 0, test_ = 0, small_ = 0, all_size_ = 0, result_ = 0;
  bool extrapolating_ = false, no_more_ = false, stuck_ = false, one_sign_ = false, failed_ = false;
};

double normal_below(double z) { return 0.5 * std::erfc(-z * 0.7071067811865475); }
double log_normal(double z) { return -0.9189385332046727 - 0.5 * z * z; }

// What the points of a part of the inner integral have in common, whatever is
// asked: the places, on both sides of 0.
struct Places {
  bool known = false;
  double at[kPoints], z[2 * kPoints], below[2 * kPoints], log[2 * kPoints];
  void fill(double a, double b) {
    places(a, b, at);
    for (int k = 0; k < kPoints; ++k) {
      const double x = 0.0 + 1 * (1.0 - at[k]) / at[k];
      z[2 * k] = x, z[2 * k + 1] = -x;
    }
    for (int k = 0; k < 2 * kPoints; ++k) below[k] = normal_below(z[k]), log[k] = log_normal(z[k]);
    known = true;
  }
};
// Parts are halves of halves, so they come again: by size and place.
const Places& places_of(double a, double b, Places& other) {
  constexpr int kDeep = 9;
  thread_local std::vector<Places> kept(std::size_t{1} << kDeep);
  const double size = b - a;
  if (size >= 1.0 / (1 << (kDeep - 1))) {
    const auto at = static_cast<std::size_t>((1.0 + a) / size);
    if (static_cast<double>(at) * size - 1.0 == a && at < kept.size()) {
      if (!kept[at].known) kept[at].fill(a, b);
      return kept[at];
    }
  }
  other.fill(a, b);
  return other;
}

struct Range {
  double q, k, df, constant;
  bool density;
};

// The inner integral, at a standard deviation. False if it has a warning.
bool inside(const Range& r, double s, double& out) {
  Integral over;
  Places other;
  Part got[2];
  const double start = r.density ? r.constant + r.df * std::log(s) - r.df * s * s / 2 : r.constant + (r.df - 1) * std::log(s) - (r.df * s * s / 2);
  const double power = r.density ? r.k - 2 : r.k - 1, move = r.q * s;
  do {
    for (int i = 0; i < over.asked; ++i) {
      const Places& p = places_of(over.lo[i], over.hi[i], other);
      double value[2 * kPoints], sum[kPoints];
      for (int k = 0; k < 2 * kPoints; ++k) {
        const double there = r.density ? move + p.z[k] : p.z[k] + move;
        double log = start + p.log[k];
        if (r.density) log = log + log_normal(there);
        value[k] = std::exp(log) * std::pow(normal_below(there) - p.below[k], power);
      }
      for (int k = 0; k < kPoints; ++k) sum[k] = value[2 * k] + value[2 * k + 1];
      got[i] = rule(over.lo[i], over.hi[i], p.at, sum);
    }
  } while (over.take(got));
  out = over.result();
  return !over.failed();
}

using Numbers = py::array_t<double, py::array::c_style>;

// The density or the distribution for each q, k and df. False if left undone.
bool studentized(const Numbers& q, const Numbers& k, const Numbers& df, const Numbers& constant, bool density, py::array& out) {
  const i64 n = q.size();
  if (n < 1 || k.size() != n || df.size() != n || constant.size() != n || out.size() != n || !is_type<double>(out) || !plain(out) || !out.writeable()) return false;
  auto* to = static_cast<double*>(out.mutable_data());
  std::vector<Range> asked;
  for (i64 i = 0; i < n; ++i) asked.push_back({q.data()[i], k.data()[i], df.data()[i], constant.data()[i], density});
  const py::gil_scoped_release free;
  struct Job {
    i64 range;
    int part, point;
    double s, value;
  };
  std::vector<Integral> all(asked.size());
  std::vector<i64> open;
  for (i64 i = 0; i < n; ++i) open.push_back(i);
  std::vector<double> at(asked.size() * 2 * kPoints);
  while (!open.empty()) {
    std::vector<Job> jobs;
    for (const i64 i : open) {
      const Integral& one = all[static_cast<std::size_t>(i)];
      for (int p = 0; p < one.asked; ++p) {
        double* here = at.data() + (2 * i + p) * kPoints;
        places(one.lo[p], one.hi[p], here);
        for (int j = 0; j < kPoints; ++j) jobs.push_back({i, p, j, 0.0 + 1 * (1.0 - here[j]) / here[j], 0.0});
      }
    }
    std::atomic<bool> failed{false};
    std::atomic<i64> next{0};
    const i64 count = static_cast<i64>(jobs.size());
    parallel(std::min<i64>(count, api().threads()), [&](i64) {
      for (i64 j; !failed && (j = next++) < count;) {
        Job& job = jobs[static_cast<std::size_t>(j)];
        if (!inside(asked[static_cast<std::size_t>(job.range)], job.s, job.value)) failed = true;
      }
    });
    if (failed) return false;
    std::vector<i64> still;
    const Job* job = jobs.data();
    for (const i64 i : open) {
      Integral& one = all[static_cast<std::size_t>(i)];
      Part got[2];
      for (int p = 0; p < one.asked; ++p) {
        double value[kPoints];
        for (int j = 0; j < kPoints; ++j) value[j] = (job++)->value;
        got[p] = rule(one.lo[p], one.hi[p], at.data() + (2 * i + p) * kPoints, value);
      }
      if (one.take(got)) still.push_back(i);
      else if (one.failed()) return false;
      else to[i] = one.result();
    }
    open.swap(still);
  }
  return true;
}

}  // namespace

void add_studentized(py::module_& m) {
  m.def("studentized", &studentized, py::arg("q"), py::arg("k"), py::arg("df"), py::arg("constant"), py::arg("density"), py::arg("out").noconvert());
}

}  // namespace turbosci
