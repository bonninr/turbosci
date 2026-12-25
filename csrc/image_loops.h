// The inner loops of the image filters. image_loops.inl holds them once; it is
// compiled for the baseline of the platform (SSE2, or NEON on ARM64) and, on
// x86, for SSE4 and AVX2 as well.
//
// The arithmetic is that of scipy.ndimage, operation by operation, so the bits
// are the same. No loop takes memory or calls into the standard library, whose
// inline functions the linker would share between the versions.
#pragma once

#include <cstdint>

namespace turbosci {

using i64 = std::int64_t;

enum class Step : int { low, high, both };  // what a comparator keeps

// One comparator of a sorting network: the lower goes to a, the higher to b.
struct Compare {
  int a, b;
  Step keep;
};

enum class Edge : int { mirror, wrap, reflect };

constexpr i64 kStrip = 64;        // numbers that a rank filter works on at a time
constexpr int kMostRanked = 64;   // the largest footprint of a rank filter
constexpr i64 kLanes = 8;         // lines side by side in a recursive filter
constexpr int kMostAxes = 3;      // of an image that is interpolated

// Where the points of one row of an interpolated image lie.
struct Places {
  double start[kMostAxes], step[kMostAxes];  // start + column * step, or
  const double* at[kMostAxes];               // a number for every point, if not null
  double pad;                                // added at the end
};

// Weights along an axis for each of its places: weight[t * count + k] for tap t.
struct Taps {
  const i64* first;  // the number of the first tap
  const double* weight;
  i64 count;
};

template <class T>
struct ImageLoops {
  // p[k][j] is what tap k of the filter reads for number j of n.
  // symmetric 1, -1: p[0] is the first of size1 pairs, p[size1] the middle.
  void (*correlate1d)(const T* const* p, const double* w, i64 size1, i64 size2, int symmetric, i64 n, T* out);
  // Adds up from 0 in the order of the taps.
  void (*weighted)(const double* const* p, const double* w, i64 count, i64 n, T* out);
  // The lowest or highest; of equal ones, the first with `extreme` and the last
  // with `window`, which takes no NaN.
  void (*extreme)(const T* const* p, const double* add, i64 count, bool highest, i64 n, T* out);
  void (*window)(const T* const* p, i64 count, bool highest, i64 n, T* out);
  // line[i] = best of line[i] and line[i + step], for i from 0.
  void (*doubled)(T* line, i64 step, bool highest, i64 n);
  bool (*has_nan)(const T* x, i64 n);
  bool (*is_odd)(const T* x, i64 n);  // NaN, or a zero with a minus
  // kStrip numbers of the wanted rank, by a network over p[0 ... count - 1].
  void (*ranked)(const T* const* p, i64 count, const Compare* steps, i64 many, int from, T* out);
  // sum[j] += add[j] - drop[j]; out[j] = sum[j] / size
  void (*moved)(double* sum, const T* add, const T* drop, double size, i64 n, T* out);
  // kLanes lines of n numbers to one buffer side by side, and back.
  void (*gather)(const T* const* x, i64 n, double* lines);
  void (*scatter)(const double* lines, i64 n, T* const* x);
  // A running mean over `size` numbers of the lines, in place.
  void (*running)(double* lines, i64 size, i64 n);
  // The same for one line: sum += add[i] - drop[i]; out[i] = sum / size
  double (*running_line)(double sum, const T* add, const T* drop, double size, i64 n, T* out);
  // Interpolate points lo ... of a row, four at a time, and return the first
  // that is left: near an edge, or among the last few of n.
  i64 (*affine)(const T* image, const i64* shape, const i64* step, int axes, int order, const Places&, i64 lo, i64 n, T* out);
  // The taps on the axes before the last are the same for the whole row: `rows`
  // of them, at row[r], with a weight for each axis.
  i64 (*zoomed)(const T* image, i64 length, int axes, int order, const i64* row, const double* row_weight, i64 rows,
                const Taps&, i64 lo, i64 n, T* out);
};

// One factor of a Fourier transform: l1 * radix * ido numbers, with the roots of
// unity for all but the first of the ido.
struct FourierPass {
  int radix;
  i64 l1, ido;
  const double* roots;
};

// Root k of `count` is low[k & mask] * high[k >> shift], for k <= count / 2.
struct FourierRoots {
  const double *low, *high;
  i64 count, mask, shift;
};

// Fourier transforms of `ways` lines side by side, with room for as many
// numbers in a and b. The results are in the one that is returned.
struct FourierLoops {
  i64 ways;
  double* (*complex)(const FourierPass* passes, int count, bool ahead, double* a, double* b);
  double* (*real)(const FourierPass* passes, int count, bool ahead, double* a, double* b);
  // Between the transform of n real numbers and that of n / 2 complex ones.
  void (*split)(const double* from, i64 half, const double* roots, double* to);
  void (*joined)(const double* from, i64 half, const double* roots, double* to);
  // From lines with a step between the numbers, and back to them times a
  // factor: false where a result is not finite.
  void (*read)(const double* const* x, i64 step, i64 n, double* to);
  void (*read_pairs)(const double* const* x, i64 step, i64 n, bool conjugate, double* to);
  bool (*write)(const double* from, i64 n, double factor, double* const* x, i64 step);
  bool (*write_pairs)(const double* from, i64 n, double factor, bool conjugate, double* const* x, i64 step);
  // Number j of line first + k times root j * (first + k), to 2 * (k + apart * j).
  // Root 0 changes nothing but the sign of zeros, and only if `all`.
  void (*twist)(const double* from, i64 n, i64 first, i64 lines, const FourierRoots&, bool ahead, bool all, double* to, i64 apart);
};

struct Loops {
  ImageLoops<double> d;
  ImageLoops<float> f;
  // out[j] = whether all (any) of p[k][j] are 1; returns whether out differs from `is`.
  // Where `mask` is not null and 0, out is `is`.
  bool (*bytes)(const std::uint8_t* const* p, i64 count, bool any, const std::uint8_t* is, const std::uint8_t* mask, i64 n,
                std::uint8_t* out);
  // The prefilter of splines on lines side by side. power is pole^(n - 1) for
  // Edge::mirror and pole^n for Edge::reflect.
  void (*spline)(double* lines, i64 n, const double* poles, const double* powers, int count, double gain, Edge edge);
  // Second-order sections, six numbers each, over lines side by side, in place
  // from the first number to the last or back. Two states a section and line.
  void (*sections)(const double* sos, i64 count, double* lines, i64 n, bool back, double* state);
  // The same for one recursion with terms - 1 states a line.
  void (*recursive)(const double* b, const double* a, i64 terms, double* lines, i64 n, bool back, double* state);
  // The same two for one line of n numbers from x to y, which may be the same
  // place, with these steps between the numbers.
  void (*section_line)(const double* sos, i64 count, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state);
  void (*recursive_line)(const double* b, const double* a, i64 terms, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state);
  // Resamples lines side by side: the sums of `taps` numbers from place at[k]
  // on times those of h from from[k] on.
  void (*resampled)(const double* lines, const double* h, i64 taps, const i64* at, const i64* from, i64 n, double* out);
  void (*resampled_line)(const double* line, const double* h, i64 taps, const i64* at, const i64* from, i64 n, double* out);
  // -|x - place|^2 / 2 for n places of d coordinates, those of a kind `step`
  // apart, and sum += value * (part * norm).
  void (*exponents)(const double* x, const double* places, i64 d, i64 step, i64 n, double* out);
  void (*add_part)(const double* part, double value, double norm, i64 n, double* sum);
  // With rows of eight numbers: sum += v[i] * row i, in order; row i -= by *
  // v[i], and the number `next` of it to line[i] and its square to *squares;
  // the sums of all squares.
  void (*against)(const double* v, const double* rows, i64 n, double* sum);
  void (*without)(const double* v, const double* by, double* rows, i64 n, i64 next, double* line, double* squares);
  void (*squares)(const double* rows, i64 n, double* sum);
  // Copies whole cache lines past the caches; `to` starts one.
  void (*stream)(void* to, const void* from, i64 bytes);
  FourierLoops fourier;
  const char* name;
};

const Loops& loops();

}  // namespace turbosci
