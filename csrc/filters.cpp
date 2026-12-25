// Recursive filters and resampling over channels, on all cores. Each function
// says whether it did the work; if not, the call is scipy's.
//
// Many lines run side by side in vector registers. A line on its own has the
// sections of its filter side by side, or is cut into parts: a part starts some
// way ahead with a state of zeros. That state soon comes so close to the right
// one that rounding makes them the same. A part counts only if its state was,
// bit for bit, what the part before it ended with; otherwise it runs again.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "arrays.h"
#include "image_loops.h"
#include "lines.h"
#include "pool.h"

namespace turbosci {
namespace {

using Array = py::array_t<double, py::array::c_style>;

constexpr i64 kRows = 256;  // numbers of a line that are worked on together
// Fewer clock cycles than this are not worth another thread.
constexpr double kWorth = 40'000;

bool is_double(const py::array& x) { return is_type<double>(x) && plain(x); }

// ---- Recursive filters -----------------------------------------------------

// Second-order sections, or one recursion if `a` is not null.
struct Recursion {
  const double *b, *a;
  i64 count;  // sections or terms

  i64 states() const { return a ? count - 1 : 2 * count; }
  void lanes(double* lines, i64 n, bool back, double* state) const {
    if (a) loops().recursive(b, a, count, lines, n, back, state);
    else loops().sections(b, count, lines, n, back, state);
  }
  void line(const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) const {
    if (a) loops().recursive_line(b, a, count, x, xs, y, ys, n, state);
    else loops().section_line(b, count, x, xs, y, ys, n, state);
  }
  // Clock cycles for one number of a line, and for one of each of kLanes.
  double line_cost() const {
    if (a) return 9.5 + 0.2 * static_cast<double>(count);
    double all = 0;
    for (i64 left = count; left > 0; left -= 8) all += 12.5 + 0.8 * static_cast<double>(std::max<i64>(0, std::min<i64>(left, 8) - 4));
    return all;
  }
  double lanes_cost() const { return a ? 14 + 2.5 * static_cast<double>(count) : 10 + 6 * static_cast<double>(count); }

  // After about how many numbers two runs from different states are the same.
  // First the difference has to fade; what rounding leaves of it then moves
  // about among a number of states until it hits zero.
  double warm() const {
    if (a && count > 3) return std::numeric_limits<double>::infinity();
    double fade = 0, wander = 0;
    for (i64 s = 0; s < (a ? 1 : count); ++s) {
      const double a1 = a ? a[1] : b[6 * s + 4], a2 = a ? (count == 3 ? a[2] : 0.0) : b[6 * s + 5];
      const double inside = a1 * a1 - 4 * a2, radius = inside < 0 ? std::sqrt(a2) : (std::fabs(a1) + std::sqrt(inside)) / 2;
      if (!(radius < 1 - 1e-7)) return std::numeric_limits<double>::infinity();
      fade = std::max(fade, 38 / (1 - radius));
      if (a2 == 0) {
        wander += 1 / std::sqrt(1 - a1 * a1);
      } else {
        const double p = 2 / (1 - a2 * a2 - a1 * a1 * (1 - a2) / (1 + a2)), q = a1 * a2 * p / (1 + a2);
        wander += std::sqrt(p * (1 + a2 * a2 * p) - q * q);
      }
    }
    return fade + 14 * wander + 16;
  }
};

// How to cut a line: into a first part, which starts with the right state, and
// groups of kLanes parts of `length` numbers. No groups: not worth it.
struct Cut {
  i64 groups = 0, length = 0, warm = 0;
  bool shared;      // among threads
  double time = 0;  // clock cycles

  Cut(const Recursion& f, i64 n, i64 threads) : shared(threads > 1) {
    const double all = static_cast<double>(n), whole = all * f.line_cost(), ahead = f.warm(), ratio = f.lanes_cost() / f.line_cost();
    time = whole;
    if (!(ahead * 4 < all)) return;
    double best = 0.7 * whole;  // some parts may have to run again
    const auto consider = [&](i64 g, double part, double cost) {
      if (part >= 32 && cost < best) best = time = cost, groups = g, length = static_cast<i64>(part), warm = static_cast<i64>(ahead);
    };
    if (!shared) {
      const double part = (all - ahead - 1) / kLanes;
      consider(1, part, ahead * f.line_cost() + (ahead + part) * f.lanes_cost() * 1.1);
      return;
    }
    for (i64 g = 1; g < threads; g += std::max<i64>(1, g / 4)) {  // the first part takes as long as a group
      const double part = (all - ahead * (ratio + 1)) / (static_cast<double>(kLanes * g) + ratio);
      if (part < ahead / 4) break;
      consider(g, part, (ahead + part) * f.lanes_cost() * 1.25 + kWorth);
    }
  }

  // job(task) for all tasks.
  template <class F>
  void each(i64 tasks, F&& job) const {
    if (shared) return parallel(tasks, job);
    for (i64 t = 0; t < tasks; ++t) job(t);
  }
};

// One line, or a part of it: number i in the order of the filter is at x[i * xs]
// and goes to y[i * ys].
struct Line {
  const double* x;
  i64 xs;
  double* y;
  i64 ys;
};

// Parts of a line side by side, of which part l starts at first[l]. With `warm`
// numbers before them; those give no results. `state` is what they start from
// and end with, kLanes of each.
void eight_parts(const Recursion& f, const Line& line, const i64* first, i64 used, i64 length, i64 warm, double* begin, double* state) {
  alignas(64) double held[kRows * kLanes], spare[kRows];
  const auto [x, xs, y, ys] = line;
  const bool back = xs == -1;  // rows then have the order of the memory
  for (i64 at = -warm; at < length;) {
    if (at == 0) std::memcpy(begin, state, static_cast<std::size_t>(f.states() * kLanes) * sizeof(double));
    const i64 count = std::min(kRows, (at < 0 ? 0 : length) - at), low = back ? at + count - 1 : at;
    if (xs == 1 || back) {
      const double* from[kLanes];
      for (i64 l = 0; l < kLanes; ++l) from[l] = x + (first[l] + low) * xs;
      of<double>().gather(from, count, held);
    } else {
      for (i64 l = 0; l < kLanes; ++l)
        for (i64 i = 0; i < count; ++i) held[i * kLanes + l] = x[(first[l] + at + i) * xs];
    }
    f.lanes(held, count, back, state);
    if (at >= 0) {
      if (ys == xs && (ys == 1 || back)) {
        double* to[kLanes];
        for (i64 l = 0; l < kLanes; ++l) to[l] = l < used ? y + (first[l] + low) * ys : spare;
        of<double>().scatter(held, count, to);
      } else {
        for (i64 l = 0; l < used; ++l)
          for (i64 i = 0; i < count; ++i) y[(first[l] + (back ? at + count - 1 - i : at + i)) * ys] = held[i * kLanes + l];
      }
    }
    at += count;
  }
}

// A line in parts; x and y are apart in memory. `state` is what it starts from
// and what it ends with.
void in_parts(const Recursion& f, const Line& line, i64 n, const Cut& cut, double* state) {
  const i64 count = cut.groups * kLanes, lead = n - count * cut.length, many = f.states();
  const auto start = [&](i64 part) { return lead + part * cut.length; };
  // What each part started from and ended with; the first number is that of the part before.
  std::vector<double> begins(static_cast<std::size_t>(count * many)), ends(static_cast<std::size_t>((count + 1) * many));
  const auto same = [&](i64 part) {
    return !std::memcmp(&begins[static_cast<std::size_t>(part * many)], &ends[static_cast<std::size_t>(part * many)], static_cast<std::size_t>(many) * sizeof(double));
  };
  const auto run = [&](const i64* parts, i64 used, i64 warm) {
    i64 first[kLanes];
    std::vector<double> state_of(static_cast<std::size_t>(many * kLanes)), begin(state_of.size());
    for (i64 l = 0; l < kLanes; ++l) {
      const i64 part = parts[std::min(l, used - 1)];
      first[l] = start(part);
      if (!warm)
        for (i64 k = 0; k < many; ++k) state_of[static_cast<std::size_t>(k * kLanes + l)] = ends[static_cast<std::size_t>(part * many + k)];
    }
    eight_parts(f, line, first, used, cut.length, warm, begin.data(), state_of.data());
    for (i64 l = 0; l < used; ++l)
      for (i64 k = 0; k < many; ++k) begins[static_cast<std::size_t>(parts[l] * many + k)] = begin[static_cast<std::size_t>(k * kLanes + l)];
    return state_of;
  };
  std::vector<i64> parts(static_cast<std::size_t>(count));
  for (i64 p = 0; p < count; ++p) parts[static_cast<std::size_t>(p)] = p;
  std::vector<std::vector<double>> made(static_cast<std::size_t>(cut.groups));
  const auto keep = [&](i64 groups) {
    for (i64 g = 0; g < groups; ++g)
      for (i64 l = g * kLanes; l < std::min<i64>((g + 1) * kLanes, static_cast<i64>(parts.size())); ++l)
        for (i64 k = 0; k < many; ++k)
          ends[static_cast<std::size_t>((parts[static_cast<std::size_t>(l)] + 1) * many + k)] = made[static_cast<std::size_t>(g)][static_cast<std::size_t>(k * kLanes + l % kLanes)];
  };
  cut.each(cut.groups + 1, [&](i64 t) {
    if (t == 0) {
      std::copy_n(state, many, ends.data());
      f.line(line.x, line.xs, line.y, line.ys, lead, ends.data());
    } else {
      made[static_cast<std::size_t>(t - 1)] = run(&parts[static_cast<std::size_t>((t - 1) * kLanes)], kLanes, cut.warm);
    }
  });
  keep(cut.groups);
  for (int round = 0;; ++round) {
    parts.clear();
    for (i64 p = 0; p < count; ++p)
      if (!same(p)) parts.push_back(p);
    if (parts.empty()) break;
    const i64 left = static_cast<i64>(parts.size()), groups = (left + kLanes - 1) / kLanes;
    if (round == 3 || left * 2 > count) {  // some lines never come to the same state
      for (i64 p = parts[0]; p < count; ++p) {
        if (same(p)) continue;
        double* end = &ends[static_cast<std::size_t>((p + 1) * many)];
        std::copy_n(end - many, many, end);
        f.line(line.x + start(p) * line.xs, line.xs, line.y + start(p) * line.ys, line.ys, cut.length, end);
      }
      break;
    }
    cut.each(groups, [&](i64 g) { made[static_cast<std::size_t>(g)] = run(&parts[static_cast<std::size_t>(g * kLanes)], std::min(kLanes, left - g * kLanes), 0); });
    keep(groups);
  }
  std::copy_n(&ends[static_cast<std::size_t>(count * many)], many, state);
}

enum class Way { together, alone, parts };

// The quickest way for lines of n numbers.
struct Plan {
  Way way = Way::together;
  bool after = false;  // one line after the other, each on all threads

  Plan(const Recursion& f, i64 lines, i64 n) {
    const auto size = static_cast<double>(lines) * static_cast<double>(n);
    const i64 threads = std::max<i64>(1, std::min<i64>(api().threads(), static_cast<i64>(size * f.line_cost() / kWorth)));
    const auto turns = [&](i64 tasks) { return static_cast<double>((tasks + threads - 1) / threads); };
    double best = turns((lines + kLanes - 1) / kLanes) * static_cast<double>(n) * f.lanes_cost();
    const auto consider = [&](double time, Way is, bool one_by_one) {
      if (time < best) best = time, way = is, after = one_by_one;
    };
    consider(turns(lines) * static_cast<double>(n) * f.line_cost(), Way::alone, false);
    if (const Cut cut(f, n, 1); cut.groups) consider(turns(lines) * cut.time, Way::parts, false);
    if (threads > 1)
      if (const Cut cut(f, n, threads); cut.groups) consider(static_cast<double>(lines) * cut.time, Way::parts, true);
  }

  // f(line) for all lines, as planned.
  template <class F>
  void each(i64 lines, i64 n, F&& f) const {
    if (after)
      for (i64 i = 0; i < lines; ++i) f(i);
    else ranges(lines, std::min(lines, parts(lines, lines * n * 4)), [&](i64 lo, i64 hi) { for (i64 i = lo; i < hi; ++i) f(i); });
  }
  Cut cut(const Recursion& f, i64 n) const {
    Cut found(f, n, after ? api().threads() : 1);
    if (way != Way::parts) found.groups = 0;
    return found;
  }
};

// There and back again: the ends of each line are turned around its first and
// last number for `edge` numbers. `start` has the states for a first number of 1.
struct Ends {
  const double* start = nullptr;  // null: only there, from a state of zeros
  i64 edge = 0;
};

// The numbers past the ends of `width` lines side by side, in their order;
// near(i) is what lies i numbers from the end. False if one is infinite or NaN.
template <class Near>
bool turned(Near&& near, i64 edge, i64 width, bool before, double* to) {
  bool good = true;
  for (i64 i = 0; i < edge; ++i) {
    const double *last = near(0), *from = near(before ? edge - i : i + 1);
    for (i64 l = 0; l < width; ++l) good &= std::isfinite(to[i * width + l] = 2 * last[l] - from[l]);
  }
  return good;
}

// The states to start from where the first numbers are x.
bool first_states(const Recursion& f, const Ends& ends, const double* x, i64 width, double* state) {
  bool good = true;
  for (i64 k = 0; k < f.states(); ++k)
    for (i64 l = 0; l < width; ++l) good &= std::isfinite(state[k * width + l] = ends.start[k] * x[l]);
  return good;
}

// One line of n numbers. False where numpy would warn about infinite ends.
bool filter_alone(const Recursion& f, const Ends& ends, const double* x, i64 xs, double* y, i64 ys, i64 n, const Cut& cut) {
  std::vector<double> state(static_cast<std::size_t>(f.states()), 0.0);
  if (!ends.start) {
    if (cut.groups) in_parts(f, {x, xs, y, ys}, n, cut, state.data());
    else f.line(x, xs, y, ys, n, state.data());
    return true;
  }
  const i64 edge = ends.edge;
  std::vector<double> past(static_cast<std::size_t>(edge));
  if (!turned([&](i64 i) { return x + i * xs; }, edge, 1, true, past.data())) return false;
  if (!first_states(f, ends, past.data(), 1, state.data())) return false;
  f.line(past.data(), 1, past.data(), 1, edge, state.data());
  // Parts may have to run again, so what they read must stay.
  const auto between = cut.groups ? room<double>(n) : nullptr;
  double* there = cut.groups ? between.get() : y;
  const i64 step = cut.groups ? 1 : ys;
  if (cut.groups) in_parts(f, {x, xs, there, 1}, n, cut, state.data());
  else f.line(x, xs, y, ys, n, state.data());
  if (!turned([&](i64 i) { return x + (n - 1 - i) * xs; }, edge, 1, false, past.data())) return false;
  f.line(past.data(), 1, past.data(), 1, edge, state.data());
  if (!first_states(f, ends, &past.back(), 1, state.data())) return false;
  f.line(&past.back(), -1, &past.back(), -1, edge, state.data());
  const Line back{there + (n - 1) * step, -step, y + (n - 1) * ys, -ys};
  if (cut.groups) in_parts(f, back, n, cut, state.data());
  else f.line(back.x, back.xs, back.y, back.ys, n, state.data());
  return true;
}

// The lines of block b, side by side; the results go to the same places of `to`
// or, with `apart`, into its rows.
bool filter_together(const Recursion& f, const Ends& ends, const double* x, const Shape& s, i64 b, bool apart, double* to) {
  const i64 many = f.states() * kLanes, width = groups(s, b), n = s.n, edge = ends.edge;
  const auto held = room<double>(kRows * kLanes * width), spare = room<double>(kRows * kLanes);
  std::vector<double> state(static_cast<std::size_t>(many * width), 0.0);
  const auto filter = [&](double* lines, i64 length, i64 count, bool back) {
    for (i64 g = 0; g < width; ++g) f.lanes(lines + g * length * kLanes, count, back, &state[static_cast<std::size_t>(g * many)]);
  };
  const auto write = [&](i64 at, i64 count) {
    if (apart) write_rows<double>(held.get(), kRows, n, s, b, to, nullptr, spare.get(), at, count);
    else write_lines<double>(held.get(), kRows, s, b, to, nullptr, spare.get(), at, count);
  };
  const i64 blocks = (n + kRows - 1) / kRows;
  const auto there = [&] {
    for (i64 k = 0; k < blocks; ++k) {
      const i64 at = k * kRows, count = std::min(kRows, n - at);
      read_lines(x, s, b, held.get(), kRows, at, count);
      filter(held.get(), kRows, count, false);
      write(at, count);
    }
  };
  if (!ends.start) {
    there();
    return true;
  }
  const auto near = room<double>((edge + 1) * kLanes * width), past = room<double>(edge * kLanes * width);
  const auto turn = [&](bool before) {
    bool good = true;
    read_lines(x, s, b, near.get(), edge + 1, before ? 0 : n - 1 - edge, edge + 1);
    for (i64 g = 0; g < width; ++g) {
      const double* from = near.get() + g * (edge + 1) * kLanes;
      good &= turned([&](i64 i) { return from + (before ? i : edge - i) * kLanes; }, edge, kLanes, before, past.get() + g * edge * kLanes);
    }
    return good;
  };
  const auto begin = [&](i64 at) {
    bool good = true;
    for (i64 g = 0; g < width; ++g) good &= first_states(f, ends, past.get() + (g * edge + at) * kLanes, kLanes, &state[static_cast<std::size_t>(g * many)]);
    return good;
  };
  if (!turn(true) || !begin(0)) return false;
  filter(past.get(), edge, edge, false);
  there();
  if (!turn(false)) return false;
  filter(past.get(), edge, edge, false);
  if (!begin(edge - 1)) return false;
  filter(past.get(), edge, edge, true);
  for (i64 k = blocks; k-- > 0;) {
    const i64 at = k * kRows, count = std::min(kRows, n - at);
    if (apart) read_rows<double>(to, n, s, b, held.get(), kRows, at, count);
    else read_lines<double>(to, s, b, held.get(), kRows, at, count);
    filter(held.get(), kRows, count, true);
    write(at, count);
  }
  return true;
}

// Filters the lines of x along an axis, into the same places of `out` or, with
// `apart`, into its rows, one line after the other. Sections if `a` is None,
// else one recursion. With `start` there and back again.
bool filter(const Array& b, const py::object& a, const py::object& start, i64 edge, const py::array& x, int axis, bool apart, py::array& out) {
  if (!is_double(x) || !is_double(out) || !out.writeable() || axis < 0 || axis >= x.ndim() || x.size() != out.size()) return false;
  const bool sections = a.is_none(), both = !start.is_none();
  const Shape s(x, axis);
  const Array down = sections ? Array() : a.cast<Array>();
  if (sections ? b.ndim() != 2 || b.shape(1) != 6 || !b.size() : b.ndim() != 1 || b.size() != down.size() || b.size() < 2 || b.size() > 16) return false;
  const Recursion f{b.data(), sections ? nullptr : down.data(), sections ? b.shape(0) : b.size()};
  Array z;
  Ends ends;
  if (both) {
    z = start.cast<Array>();
    if (z.size() != f.states() || edge < 1 || edge >= s.n) return false;
    ends = {z.data(), edge};
  }
  const auto* from = static_cast<const double*>(x.data());
  auto* to = static_cast<double*>(out.mutable_data());
  py::gil_scoped_release nogil;
  const i64 n = s.n, lines = s.lines();
  const Plan plan(f, lines, n);
  std::atomic<bool> odd{false};  // numpy would warn about infinite ends
  if (plan.way == Way::together) {
    const i64 blocks = s.blocks();
    ranges(blocks, parts(blocks, lines * n * 2), [&](i64 lo, i64 hi) {
      for (i64 block = lo; block < hi && !odd; ++block)
        if (!filter_together(f, ends, from, s, block, apart, to)) odd = true;
    });
  } else {
    const Cut cut = plan.cut(f, n);
    plan.each(lines, n, [&](i64 i) {
      const i64 place = i / s.inner * n * s.inner + i % s.inner;
      if (!odd && !filter_alone(f, ends, from + place, s.inner, apart ? to + i * n : to + place, apart ? 1 : s.inner, n, cut)) odd = true;
    });
  }
  return !odd;
}

// Sections over the rows of x, in place, from the states (rows, sections, 2)
// to those after the last number.
bool filter_on(const Array& sos, py::array& x, py::array& states) {
  if (!is_double(x) || !is_double(states) || !x.writeable() || !states.writeable() || x.ndim() != 2 || sos.ndim() != 2 || sos.shape(1) != 6)
    return false;
  const Recursion f{sos.data(), nullptr, sos.shape(0)};
  const i64 many = f.states();
  if (!many || states.size() != x.shape(0) * many) return false;
  const Shape s(x, 1);
  auto *at = static_cast<double*>(x.mutable_data()), *z = static_cast<double*>(states.mutable_data());
  py::gil_scoped_release nogil;
  const i64 n = s.n, lines = s.outer;
  const Plan plan(f, lines, n);
  if (plan.way != Way::together) {
    const Cut cut = plan.cut(f, n);
    plan.each(lines, n, [&](i64 i) {
      double *line = at + i * n, *state = z + i * many;
      if (!cut.groups) return f.line(line, 1, line, 1, n, state);
      const auto kept = room<double>(n);
      ranges(n, plan.after ? parts(n, n) : 1, [&](i64 lo, i64 hi) { copy_numbers(line + lo, hi - lo, kept.get() + lo); });
      in_parts(f, {kept.get(), 1, line, 1}, n, cut, state);
    });
    return true;
  }
  const i64 blocks = s.blocks();
  ranges(blocks, parts(blocks, lines * n * 2), [&](i64 lo, i64 hi) {
    const auto held = room<double>(kRows * kLanes), spare = room<double>(kRows * kLanes), state = room<double>(many * kLanes);
    for (i64 b = lo; b < hi; ++b) {
      const i64 used = std::min(kLanes, lines - b * kLanes);
      for (i64 k = 0; k < many; ++k)
        for (i64 l = 0; l < kLanes; ++l) state[k * kLanes + l] = z[(b * kLanes + std::min(l, used - 1)) * many + k];
      for (i64 first = 0; first < n; first += kRows) {
        const i64 count = std::min(kRows, n - first);
        read_lines<double>(at, s, b, held.get(), kRows, first, count);
        f.lanes(held.get(), count, false, state.get());
        write_lines<double>(held.get(), kRows, s, b, at, nullptr, spare.get(), first, count);
      }
      for (i64 k = 0; k < many; ++k)
        for (i64 l = 0; l < used; ++l) z[(b * kLanes + l) * many + k] = state[k * kLanes + l];
    }
  });
  return true;
}

// ---- Resampling ------------------------------------------------------------

// upfirdn with zeros past the edges. h as scipy keeps it: the numbers of each
// phase from the last to the first, one phase after the other.
//
// Result k + up reads the numbers `down` places after those of result k, with
// the same weights. So the parts of a line that begin whole periods apart run
// side by side in the same way as lines do.
bool resample(const py::array& x, const Array& h, py::array& out, i64 up, i64 down, int axis) {
  if (!is_double(x) || !is_double(out) || !out.writeable() || x.ndim() != out.ndim() || axis < 0 || axis >= x.ndim()) return false;
  if (up < 1 || down < 1 || h.size() < up || h.size() % up) return false;
  for (int i = 0; i < x.ndim(); ++i)
    if (i != axis && x.shape(i) != out.shape(i)) return false;
  for (i64 k = 0; k < h.size(); ++k)
    if (!std::isfinite(h.data()[k])) return false;
  const Shape s(x, axis), made(out, axis);
  const i64 taps = h.size() / up, before = taps - 1, n = s.n, results = made.n, lines = s.lines();
  // Result k starts at number k * down / up - before.
  if ((results - 1) * down / up >= n + before) return false;
  const auto* from = static_cast<const double*>(x.data());
  auto* to = static_cast<double*>(out.mutable_data());
  py::gil_scoped_release nogil;
  // Parts that read about kRows numbers more than the filter is long.
  i64 periods = std::max<i64>(1, (kRows + taps) / down), count = (results + periods * up - 1) / (periods * up);
  if (lines * count < kLanes) {
    periods = std::max<i64>(1, (results + kLanes * up - 1) / (kLanes * up));
    count = (results + periods * up - 1) / (periods * up);
  }
  i64 length = periods * up;
  const bool alone = lines * count < 3;  // too few to fill a register
  if (alone) count = 1, length = results;
  std::vector<i64> at(static_cast<std::size_t>(length)), phase(at.size());
  for (i64 k = 0; k < length; ++k) at[static_cast<std::size_t>(k)] = k * down / up, phase[static_cast<std::size_t>(k)] = k * down % up * taps;
  const i64 reads = at.back() + taps, tasks = (lines * count + (alone ? 0 : kLanes - 1)) / (alone ? 1 : kLanes);
  const auto start = [&](i64 line, const Shape& of) { return line / s.inner * of.n * s.inner + line % s.inner; };
  ranges(tasks, parts(tasks, lines * results * std::max<i64>(1, taps / 4)), [&](i64 lo, i64 hi) {
    const i64 width = alone ? 1 : kLanes, inner = s.inner;
    const auto held = room<double>(reads * width), sums = room<double>(length * width), spare = room<double>(length);
    for (i64 t = lo; t < hi; ++t) {
      const double* line[kLanes];
      double* target[kLanes];
      i64 first[kLanes], items[kLanes];  // the number that a part reads first; how many results it has
      for (i64 l = 0; l < width; ++l) {
        const i64 k = std::min(t * width + l, lines * count - 1), part = k / lines;
        line[l] = from + start(k % lines, s);
        first[l] = part * periods * down - before;
        items[l] = t * width + l < lines * count ? std::min(length, results - part * length) : 0;
        target[l] = items[l] ? to + start(k % lines, made) + part * length * inner : spare.get();
      }
      // Which numbers exist; the others are zeros.
      const auto exist = [&](i64 l) { return std::pair(std::clamp<i64>(-first[l], 0, reads), std::clamp<i64>(n - first[l], std::clamp<i64>(-first[l], 0, reads), reads)); };
      bool within = inner == 1 && !alone, beside = inner > 1 && !alone, full = !alone;
      for (i64 l = 0; l < width; ++l) {
        within = within && first[l] >= 0 && first[l] + reads <= n;
        beside = beside && first[l] == first[0] && line[l] == line[0] + l;
        full = full && (items[l] == length || (!items[l] && !beside));
      }
      if (within) {
        const double* rows[kLanes];
        for (i64 l = 0; l < kLanes; ++l) rows[l] = line[l] + first[l];
        of<double>().gather(rows, reads, held.get());
      } else if (beside) {
        const auto [a, b] = exist(0);
        std::fill_n(held.get(), a * kLanes, 0.0);
        for (i64 i = a; i < b; ++i) std::memcpy(held.get() + i * kLanes, line[0] + (first[0] + i) * inner, kLanes * sizeof(double));
        std::fill(held.get() + b * kLanes, held.get() + reads * kLanes, 0.0);
      } else {
        for (i64 l = 0; l < width; ++l) {
          const auto [a, b] = exist(l);
          double* place = held.get() + l;
          for (i64 i = 0; i < a; ++i) place[i * width] = 0.0;
          for (i64 i = a; i < b; ++i) place[i * width] = line[l][(first[l] + i) * inner];
          for (i64 i = b; i < reads; ++i) place[i * width] = 0.0;
        }
      }
      (alone ? loops().resampled_line : loops().resampled)(held.get(), h.data(), taps, at.data(), phase.data(), length, sums.get());
      if (full && inner == 1) {
        of<double>().scatter(sums.get(), length, target);
      } else if (full && beside) {
        for (i64 k = 0; k < length; ++k) std::memcpy(target[0] + k * inner, sums.get() + k * kLanes, kLanes * sizeof(double));
      } else {
        for (i64 l = 0; l < width; ++l)
          for (i64 k = 0; k < items[l]; ++k) target[l][k * inner] = sums[k * width + l];
      }
    }
  });
  return true;
}

}  // namespace

void add_filters(py::module_& m) {
  m.def("line_filter", &filter);
  m.def("line_filter_on", &filter_on);
  m.def("line_resample", &resample);
}

}  // namespace turbosci
