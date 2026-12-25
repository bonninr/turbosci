// Rows of numbers drawn from a sample, by the numbers that numpy's Generator
// gives with its usual bits, PCG64 (O'Neill): integers below n by Lemire's
// method from halves of the 64 random bits. The generator can jump ahead, so
// each thread starts at its own place.
#include <vector>

#include "arrays.h"
#include "lines.h"

namespace turbosci {
namespace {

#if defined(__SIZEOF_INT128__)
using Wide = unsigned __int128;

constexpr Wide kFactor = Wide{2549297995355413924ULL} << 64 | 4865540595714422341ULL;

struct Generator {
  Wide state, step;

  std::uint64_t next() {
    state = state * kFactor + step;
    const auto x = static_cast<std::uint64_t>(state >> 64) ^ static_cast<std::uint64_t>(state);
    const auto turn = static_cast<unsigned>(state >> 122);
    return x >> turn | x << (-turn & 63);
  }
  void skip(std::uint64_t count) {
    Wide factor = kFactor, plus = step, all = 1, sum = 0;
    for (; count; count >>= 1) {
      if (count & 1) all *= factor, sum = sum * factor + plus;
      plus = (factor + 1) * plus;
      factor *= factor;
    }
    state = all * state + sum;
  }
};

// f(draw) for the 32 random bits number first ... first + count - 1. `half` is
// the one that was left from before, if `has`.
template <class F>
void draws(Generator from, bool has, std::uint32_t half, i64 first, i64 count, F&& f) {
  if (count > 0 && has && first == 0) f(half), ++first, --count;
  const i64 at = first - (has ? 1 : 0);
  from.skip(static_cast<std::uint64_t>(at / 2));
  if (count > 0 && at % 2) f(static_cast<std::uint32_t>(from.next() >> 32)), --count;
  for (; count >= 2; count -= 2) {
    const std::uint64_t both = from.next();
    f(static_cast<std::uint32_t>(both));
    f(static_cast<std::uint32_t>(both >> 32));
  }
  if (count > 0) f(static_cast<std::uint32_t>(from.next()));
}

template <class T>
void take(const T* x, std::uint32_t n, T* out, i64 size, Generator from, bool has, std::uint32_t half, i64* used) {
  // A draw u gives u * n / 2^32, but for a few that would favour some results.
  const std::uint32_t least = static_cast<std::uint32_t>(-n) % n;
  const i64 count = parts(size, 4 * size);
  std::vector<i64> before(static_cast<std::size_t>(count + 1));
  if (least)
    parallel(count, [&](i64 t) {
      const i64 lo = size * t / count, hi = size * (t + 1) / count;
      i64 refused = 0;
      draws(from, has, half, lo, hi - lo, [&](std::uint32_t u) { refused += static_cast<std::uint32_t>(u * n) < least; });
      before[static_cast<std::size_t>(t + 1)] = refused;
    });
  for (i64 t = 0; t < count; ++t) before[static_cast<std::size_t>(t + 1)] += before[static_cast<std::size_t>(t)];
  parallel(count, [&](i64 t) {
    const i64 lo = size * t / count, hi = size * (t + 1) / count;
    T* to = out + lo - before[static_cast<std::size_t>(t)];
    draws(from, has, half, lo, hi - lo, [&](std::uint32_t u) {
      const std::uint64_t m = std::uint64_t{u} * n;
      if (static_cast<std::uint32_t>(m) >= least) *to++ = x[m >> 32];
    });
  });
  // As many more as were refused.
  i64 at = size;
  T* to = out + size - before.back();
  while (to < out + size)
    draws(from, has, half, at++, 1, [&](std::uint32_t u) {
      const std::uint64_t m = std::uint64_t{u} * n;
      if (static_cast<std::uint32_t>(m) >= least) *to++ = x[m >> 32];
    });
  *used = at;
}

// Fills out from x, and gives back the generator's (state high, low, whether
// there is a half left, the last half); None if left undone.
py::object resample(const py::array& x, std::uint64_t high, std::uint64_t low, std::uint64_t step_high, std::uint64_t step_low, bool has, std::uint32_t half,
                    py::array& out) {
  if (x.ndim() != 1 || !plain(x) || !plain(out) || !out.writeable() || x.dtype().char_() != out.dtype().char_() || x.size() < 2 || x.size() >= i64{1} << 31)
    return py::none();
  Generator from{Wide{high} << 64 | low, Wide{step_high} << 64 | step_low};
  const auto n = static_cast<std::uint32_t>(x.size());
  const i64 size = out.size(), item = x.itemsize();
  const void* data = x.data();
  void* to = out.mutable_data();
  if (item != 8 && item != 4) return py::none();
  {
    const py::gil_scoped_release free;
    i64 used = 0;
    if (item == 8) take(static_cast<const std::uint64_t*>(data), n, static_cast<std::uint64_t*>(to), size, from, has, half, &used);
    else take(static_cast<const std::uint32_t*>(data), n, static_cast<std::uint32_t*>(to), size, from, has, half, &used);
    const i64 halves = used - (has ? 1 : 0);
    if (halves > 0) {
      from.skip(static_cast<std::uint64_t>((halves + 1) / 2 - 1));
      half = static_cast<std::uint32_t>(from.next() >> 32);
    }
    has = halves % 2 != 0;
  }
  return py::make_tuple(static_cast<std::uint64_t>(from.state >> 64), static_cast<std::uint64_t>(from.state), has, half);
}
#else
py::object resample(const py::array&, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, bool, std::uint32_t, py::array&) { return py::none(); }
#endif

}  // namespace

void add_resample(py::module_& m) {
  m.def("resample", &resample, py::arg("x"), py::arg("high"), py::arg("low"), py::arg("step_high"), py::arg("step_low"), py::arg("has"), py::arg("half"),
        py::arg("out").noconvert());
}

}  // namespace turbosci
