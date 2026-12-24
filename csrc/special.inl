// Included by special_*.cpp, which define for vectors V of kLanes doubles:
//   fma(a, b, c) = a * b + c, fnma(a, b, c) = c - a * b, rounded once,
//   root(a), bits(M) = the signs, one bit for each number.
//
// The formulas, their coefficients and the order of the sums are those of the
// Cephes library as scipy has it (see NOTICE): the same sums and products give
// the same bits. exp, log, sin and cos are computed with some 60 bits and
// taken wherever their rounding is beyond doubt for every function that errs
// by no more than glibc states for its own; elsewhere glibc answers.
#include <cmath>
#include <cstdint>
#include <cstring>

#include "special_tables.h"

namespace turbosci {
namespace {

using i64 = std::int64_t;

#define INLINE_LAMBDA __attribute__((always_inline))
INLINE V all(double x) { return x - V{}; }
INLINE V load(const double* p) {
  V x;
  __builtin_memcpy(&x, p, sizeof x);
  return x;
}
INLINE void store(double* p, V x) { __builtin_memcpy(p, &x, sizeof x); }
INLINE V size(V x) { return (V)((M)x & INT64_MAX); }
INLINE V flipped(V x, M where) { return (V)((M)x ^ (where & INT64_MIN)); }
INLINE bool any(M m) { return bits(m) != 0; }

// ---- The C library's functions ---------------------------------------------

using Plain = double (*)(double);
double plain_exp(double x) { return std::exp(x); }
double plain_log(double x) { return std::log(x); }
double plain_sin(double x) { return std::sin(x); }
double plain_cos(double x) { return std::cos(x); }

__attribute__((noinline)) V asked(V y, V x, unsigned where, Plain f) {
  double from[kLanes], to[kLanes];
  store(from, x);
  store(to, y);
  for (; where; where &= where - 1) {
    const int l = __builtin_ctz(where);
    to[l] = f(from[l]);
  }
  return load(to);
}
// y = f(x), but for the places in doubt that anybody needs.
INLINE V settled(V y, V x, M doubt, M need, Plain f) {
  const unsigned where = bits(doubt & need);
  return __builtin_expect(where != 0, 0) ? asked(y, x, where, f) : y;
}

// Rows of a table, turned round.
struct Row {
  V a, b, c, d;
};
INLINE Row pick(const double (*table)[4], M at) {
  i64 i[kLanes];
  __builtin_memcpy(i, &at, sizeof i);
  const V p = load(table[i[0]]), q = load(table[i[1]]), r = load(table[i[2]]), s = load(table[i[3]]);
  const V pq = __builtin_shufflevector(p, q, 0, 4, 2, 6), rs = __builtin_shufflevector(r, s, 0, 4, 2, 6);
  const V pq1 = __builtin_shufflevector(p, q, 1, 5, 3, 7), rs1 = __builtin_shufflevector(r, s, 1, 5, 3, 7);
  return {__builtin_shufflevector(pq, rs, 0, 1, 4, 5), __builtin_shufflevector(pq1, rs1, 0, 1, 4, 5),
          __builtin_shufflevector(pq, rs, 2, 3, 6, 7), __builtin_shufflevector(pq1, rs1, 2, 3, 6, 7)};
}
INLINE Row pick(const double (*table)[2], M at) {
  typedef double H __attribute__((vector_size(16)));
  i64 i[kLanes];
  __builtin_memcpy(i, &at, sizeof i);
  H h[kLanes];
  for (int l = 0; l < kLanes; ++l) __builtin_memcpy(&h[l], table[i[l]], sizeof(H));
  const V p = __builtin_shufflevector(h[0], h[2], 0, 1, 2, 3), q = __builtin_shufflevector(h[1], h[3], 0, 1, 2, 3);
  return {__builtin_shufflevector(p, q, 0, 4, 2, 6), __builtin_shufflevector(p, q, 1, 5, 3, 7), V{}, V{}};
}

constexpr double kShift = 0x1.8p52;  // added to a number, leaves it whole in the lowest bits

// high + low, rounded. `doubt`: where an error of `margin` units in the last
// place, theirs and ours together, could round it to a neighbour.
INLINE V joined(V high, V low, double margin, M& doubt) {
  const V y = high + low, error = low - (y - high);
  doubt = ~(M)(fma(error, all(0.5 / (0.5 - margin)), y) == y);
  // Below a power of two the units are half as large.
  doubt |= (M)((M)y << 12 == 0) & (M)(error * y < 0);
  return y;
}

INLINE V c_exp(V x, M need) {
  const V s = size(x);
  const M beyond = ~(M)(s < 700.0);
  const V v = (V)((M)x & ~beyond & (M)(s >= 0x1p-54));
  const V k = fma(v, all(0x1.71547652b82fep+6), all(kShift)), n = k - kShift;
  const V first = fnma(n, all(kLn2Over64[0]), v);  // exact
  const V r = first + fnma(n, all(kLn2Over64[1]), V{}), r2 = r * r;
  // r^2 / 2! + ... + r^6 / 6!
  const V p01 = fma(r, all(1.0 / 6), all(0.5)), p23 = fma(r, all(1.0 / 120), all(1.0 / 24));
  const V p = r2 * fma(r2, fma(r2, all(1.0 / 720), p23), p01);
  const Row t = pick(kExp, (M)k & 63);
  const V tr = t.a * r, tr_low = fma(t.a, r, -tr), sum = t.a + tr, sum_low = tr - (sum - t.a);
  M doubt;
  const V y = joined(sum, fma(t.a, p, fma(t.b, r, t.b)) + (sum_low + tr_low), 0.02, doubt);
  return settled((V)((M)y + ((M)k >> 6 << 52)), x, doubt | beyond, need, plain_exp);
}

INLINE V c_log(V x, M need) {
  const M beyond = ~((M)(x >= 0x1p-1022) & (M)(x < 0x1p1023));
  const M from = ((M)x & ~beyond) | ((M)all(1) & beyond);
  // x = 2^k z; log(z) = log(c) + log(1 + r)
  const M over = from - kLogOffset, power = over >> 52;
  const Row t = pick(kLog, over >> 45 & 127);
  const V r = fma((V)(from - (power << 52)), t.a, all(-1.0));  // exact
  const V k = (V)(power + (M)all(kShift)) - kShift;
  const V r2 = r * r, whole_part = fma(k, all(kLn2[0]), t.b);  // exact
  const V high = whole_part + r, low = whole_part - high + r;
  const V a = fma(r, all(1.0 / 3), all(-1.0 / 2)), b = fma(r, all(1.0 / 5), all(-1.0 / 4));
  const V c = fma(r, all(1.0 / 7), all(-1.0 / 6)), d = fma(r, all(1.0 / 9), all(-1.0 / 8));
  const V p = fma(r2 * r2, fma(r2, d, c), fma(r2, b, a));
  M doubt;
  const V y = joined(high, fma(r2, p, fma(k, all(kLn2[1]), t.c) + low), 0.036, doubt);
  return settled(y, x, doubt | beyond, need, plain_log);
}

// x = k pi / 128 + r, for 1 < x < 25000 where anybody needs it.
struct Turn {
  V n, r, r_low;
  M k;
};
INLINE Turn turn_of(V x, M need) {
  const V v = (V)((M)x & need);
  const V k = fma(v, all(0x1.45f306dc9c883p+5), all(kShift)), n = k - kShift;
  const V r1 = fnma(n, all(kPiOver128[0]), v);  // exact
  const V r = fnma(n, all(kPiOver128[1]), r1);
  return {n, r, fnma(n, all(kPiOver128[2]), fnma(n, all(kPiOver128[1]), r1 - r)), (M)k};
}
// sin(x), or cos(x) half a turn of the table on.
template <int kTurn>
INLINE V c_sine(V x, const Turn& at, M need) {
  const Row t = pick(kSin, (at.k + kTurn) & 127);  // sin and cos of k pi / 128, each with its rest
  const V r = at.r, r2 = r * r, cr = t.c * r, cr_low = fma(t.c, r, -cr), high = t.a + cr, low = t.a - high + cr;
  const V even = r2 * fma(r2, fma(r2, all(-1.0 / 720), all(1.0 / 24)), all(-0.5));
  const V odd = r2 * fma(r2, fma(r2, all(-1.0 / 5040), all(1.0 / 120)), all(-1.0 / 6));
  const V small = fma(t.c, at.r_low, fma(t.d, r, t.b)) + (low + cr_low);
  M doubt;
  const V y = joined(high, fma(t.a, even, fma(cr, odd, small)), 0.056, doubt);
  // Next to a multiple of pi nearly all of x cancels, and r_low is too coarse.
  doubt |= (M)(size(y) < 0x1p-10);
  return settled((V)((M)y ^ (at.k + kTurn) << 56 >> 63 << 63), x, doubt, need, kTurn ? plain_cos : plain_sin);
}

// ---- Polynomials -----------------------------------------------------------

template <int N>
INLINE V poly(V x, const double (&c)[N]) {
  V y = all(c[0]);
  for (int i = 1; i < N; ++i) y = y * x + c[i];
  return y;
}
// With a first coefficient of 1 that is left out.
template <int N>
INLINE V monic(V x, const double (&c)[N]) {
  V y = x + c[0];
  for (int i = 1; i < N; ++i) y = y * x + c[i];
  return y;
}

// ---- The error function ----------------------------------------------------

constexpr double kErfcP[] = {2.46196981473530512524E-10, 5.64189564831068821977E-1, 7.46321056442269912687E0,
                             4.86371970985681366614E1,   1.96520832956077098242E2,  5.26445194995477358631E2,
                             9.34528527171957607540E2,   1.02755188689515710272E3,  5.57535335369399327526E2};
constexpr double kErfcQ[] = {1.32281951154744992508E1, 8.67072140885989742329E1, 3.54937778887819891062E2, 9.75708501743205489753E2,
                             1.82390916687909736289E3, 2.24633760818710981792E3, 1.65666309194161350182E3, 5.57535340817727675546E2};
constexpr double kErfT[] = {9.60497373987051638749E0, 9.00260197203842689217E1, 2.23200534594684319226E3, 7.00332514112805075473E3,
                            5.55923013010394962768E4};
constexpr double kErfU[] = {3.35617141647503099647E1, 5.21357949780152679795E2, 4.59432382970980127987E3, 2.26290000613890934246E4,
                            4.92673942608635921086E4};

// erf(a), or 1 - erf(a) in the places of `mid`; 0 <= a, 1 <= a < 8 there.
INLINE V erf_or_rest(V a, M mid) {
  const V square = a * a;
  V n = a * poly(square, kErfT), d = monic(square, kErfU);
  if (any(mid)) {
    const V e = c_exp(-square, mid);
    n = mid ? e * poly(a, kErfcP) : n;
    d = mid ? monic(a, kErfcQ) : d;
  }
  return n / d;
}

struct Erf {
  static INLINE V run(V x, M&) {
    const V a = size(x);
    const M far = (M)(a > 6.0), mid = (M)(a > 1.0) & ~far;  // from 6 on the rest is lost next to 1
    const V y = erf_or_rest(a, mid), z = mid ? 1.0 - y : y;
    return flipped(far ? all(1) : z, (M)x);
  }
};

struct Erfc {
  static INLINE V run(V x, M& left) {
    const V a = size(x);
    left |= (M)(a >= 8.0);
    const M mid = (M)(a >= 1.0) & ~left;
    const V y = erf_or_rest(a, mid);
    const V near = 1.0 - flipped(y, (M)x), rest = x < 0.0 ? 2.0 - y : y;
    return mid ? rest : near;
  }
};

struct Ndtr {
  static INLINE V run(V given, M& left) {
    const V x = given * 0.707106781186547524401, a = size(x);
    left |= (M)(a >= 8.0);
    const M mid = (M)(a >= 1.0) & ~left;
    const V y = erf_or_rest(a, mid);
    const V near = 0.5 + 0.5 * flipped(y, (M)x), half = 0.5 * y, rest = x > 0.0 ? 1.0 - half : half;
    return mid ? rest : near;
  }
};

struct Expit {
  static INLINE V run(V x, M& left) { return 1.0 / (1.0 + c_exp(-x, ~left)); }
};

// ---- The logarithm of the gamma function -----------------------------------

constexpr double kGammaA[] = {8.11614167470508450300E-4, -5.95061904284301438324E-4, 7.93650340457716943945E-4,
                              -2.77777777730099687205E-3, 8.33333333333331927722E-2};
constexpr double kGammaB[] = {-1.37825152569120859100E3, -3.88016315134637840924E4, -3.31612992738871184744E5,
                              -1.16237097492762307383E6, -1.72173700820839662146E6, -8.53555664245765465627E5};
constexpr double kGammaC[] = {-3.51815701436523470549E2, -1.70642106651881159223E4, -2.20528590553854454839E5,
                              -1.13933444367982507207E6, -2.53252307177582951285E6, -2.01889141433532773231E6};
constexpr double kGammaLarge[] = {7.9365079365079365079365e-4, -2.7777777777777777777778e-3, 0.0833333333333333333333};

struct Gammaln {
  static INLINE V run(V x, M& left) {
    left |= ~((M)(x > 0.0) & (M)(x <= 1e8));
    const M small = (M)(x < 13.0) & ~left, large = ~small & ~left;
    V z = all(1), rest = V{};
    if (any(small)) {
      // scipy goes down from x in steps of 1 to below 3 and multiplies on the
      // way. Here all take the same steps, with a factor of 1 once there.
      V p = V{}, u = x;
      const auto steps = [&](int first, int last) INLINE_LAMBDA {
        for (int j = first; j <= last; ++j) {
          const M go = small & (M)(u >= 3.0);
          const V next = x - static_cast<double>(j);
          z = z * (go ? next : all(1));
          p = go ? all(-static_cast<double>(j)) : p;
          u = go ? next : u;
        }
      };
      if (any(small & (M)(x >= 3.0))) steps(1, 5);
      if (any(small & (M)(u >= 3.0))) steps(6, 10);
      const M low = small & (M)(x < 2.0);
      if (any(low)) {  // up to 2 or more, in one step or two
        const M two = low & (M)(x + 1.0 < 2.0);
        const V once = 1.0 / x;
        z = low ? (two ? once / (x + 1.0) : once) : z;
        p = low ? (two ? all(2) : all(1)) : p;
        u = low ? x + p : u;
      }
      const V t = x + (p - 2.0);
      rest = u == 2.0 ? V{} : t * poly(t, kGammaB) / monic(t, kGammaC);
    }
    const V log = c_log(small ? z : x, ~left);
    V y = log + rest;
    if (any(large)) {
      const V q = (x - 0.5) * log - x + 0.91893853320467274178, p = 1.0 / (x * x);
      const V n = x < 1000.0 ? poly(p, kGammaA) : poly(p, kGammaLarge);
      y = large ? q + n / x : y;
    }
    return y;
  }
};

// ---- Its derivative --------------------------------------------------------

constexpr double kPsiA[] = {8.33333333333333333333E-2,  -2.10927960927960927961E-2, 7.57575757575757575758E-3, -4.16666666666666666667E-3,
                            3.96825396825396825397E-3, -8.33333333333333333333E-3, 8.33333333333333333333E-2};
constexpr double kPsiP[] = {-0.0020713321167745952, -0.045251321448739056, -0.28919126444774784,
                            -0.65031853770896507,   -0.32555031186804491,  0.25479851061131551};
constexpr double kPsiQ[] = {-0.55789841321675513e-6, 0.0021284987017821144, 0.054151797245674225, 0.43593529692665969,
                            1.4606242909763515,      2.0767117023730469,    1.0};

struct Psi {
  static INLINE V run(V given, M& left) {
    left |= ~((M)(given > 0.0) & (M)(given < 1e17));
    // Whole numbers up to 10 are sums of their own.
    left |= (M)(given <= 10.0) & (M)(given + kShift - kShift == given);
    const M small = (M)(given < 10.0) & ~left, large = ~small & ~left;
    V x = given, y = V{};
    if (any(small)) {
      const M first = small & (M)(x < 1.0);
      y = first ? y - 1.0 / x : y;
      x = first ? x + 1.0 : x;
      for (M go = small & (M)(x > 2.0); any(go); go &= (M)(x > 2.0)) {
        x = go ? x - 1.0 : x;
        y = go ? y + 1.0 / x : y;
      }
      const V g = x - 1569415565.0 / 1073741824.0 - (381566830.0 / 1073741824.0) / 1073741824.0 - 0.9016312093258695918615325266959189453125e-19;
      const V r = poly(x - 1.0, kPsiP) / poly(x - 1.0, kPsiQ);
      y = y + (g * static_cast<double>(0.99558162689208984f) + g * r);
    }
    if (any(large)) {
      const V z = 1.0 / (x * x), found = c_log(x, large) - 0.5 / x - z * poly(z, kPsiA);
      y = large ? found : y;
    }
    return y;
  }
};

// ---- The Bessel function ---------------------------------------------------

constexpr double kJ0PP[] = {7.96936729297347051624E-4, 8.28352392107440799803E-2, 1.23953371646414299388E0, 5.44725003058768775090E0,
                            8.74716500199817011941E0,  5.30324038235394892183E0,  9.99999999999999997821E-1};
constexpr double kJ0PQ[] = {9.24408810558863637013E-4, 8.56288474354474431428E-2, 1.25352743901058953537E0, 5.47097740330417105182E0,
                            8.76190883237069594232E0,  5.30605288235394617618E0,  1.00000000000000000218E0};
constexpr double kJ0QP[] = {-1.13663838898469149931E-2, -1.28252718670509318512E0, -1.95539544257735972385E1, -9.32060152123768231369E1,
                            -1.77681167980488050595E2,  -1.47077505154951170175E2, -5.14105326766599330220E1, -6.05014350600728481186E0};
constexpr double kJ0QQ[] = {6.43178256118178023184E1, 8.56430025976980587198E2, 3.88240183605401609683E3, 7.24046774195652478189E3,
                            5.93072701187316984827E3, 2.06209331660327847417E3, 2.42005740240291393179E2};
constexpr double kJ0RP[] = {-4.79443220978201773821E9, 1.95617491946556577543E12, -2.49248344360967716204E14, 9.70862251047306323952E15};
constexpr double kJ0RQ[] = {4.99563147152651017219E2,  1.73785401676374683123E5,  4.84409658339962045305E7,  1.11855537045356834862E10,
                            2.11277520115489217587E12, 3.10518229857422583814E14, 3.18121955943204943306E16, 1.71086294081043136091E18};

struct J0 {
  static INLINE V run(V given, M& left) {
    const V x = size(given), z = x * x;
    left |= (M)(x > 20000.0);
    const M large = (M)(x > 5.0) & ~left;
    if (!any(large)) return x < 1.0e-5 ? 1.0 - z / 4.0 : near(z) / monic(z, kJ0RQ);
    const V w = 5.0 / x, square = 25.0 / z;
    // One division for the first quotient of either kind.
    const V p = (large ? poly(square, kJ0PP) : near(z)) / (large ? poly(square, kJ0PQ) : monic(z, kJ0RQ));
    const V q = w * (poly(square, kJ0QP) / monic(square, kJ0QQ));
    const M mid = (M)(x < 10.0);
    const V at = mid ? x - 0.785398163397448309616 : x;
    const Turn turn = turn_of(at, large);
    const V s = c_sine<0>(at, turn, large), c = c_sine<64>(at, turn, large);
    const V found = mid ? (p * c - q * s) * 7.978845608028653558798921198687637369517E-1
                        : ((p + q) * c + (p - q) * s) * 5.641895835477562869480794515607725858441E-1;
    return large ? found / root(x) : x < 1.0e-5 ? 1.0 - z / 4.0 : p;
  }
  static INLINE V near(V z) { return (z - 5.78318596294678452118E0) * (z - 3.04712623436620863991E1) * poly(z, kJ0RP); }
};

// ---- The inverse of ndtr ---------------------------------------------------

constexpr double kNdtriP0[] = {-5.99633501014107895267E1, 9.80010754185999661536E1, -5.66762857469070293439E1, 1.39312609387279679503E1,
                               -1.23916583867381258016E0};
constexpr double kNdtriQ0[] = {1.95448858338141759834E0, 4.67627912898881538453E0,  8.63602421390890590575E1, -2.25462687854119370527E2,
                               2.00260212380060660359E2, -8.20372256168333339912E1, 1.59056225126211695515E1, -1.18331621121330003142E0};
constexpr double kNdtriP1[] = {4.05544892305962419923E0,   3.15251094599893866154E1,   5.71628192246421288162E1,
                               4.40805073893200834700E1,   1.46849561928858024014E1,   2.18663306850790267539E0,
                               -1.40256079171354495875E-1, -3.50424626827848203418E-2, -8.57456785154685413611E-4};
constexpr double kNdtriQ1[] = {1.57799883256466749731E1, 4.53907635128879210584E1,   4.13172038254672030440E1,   1.50425385692907503408E1,
                               2.50464946208309415979E0, -1.42182922854787788574E-1, -3.80806407691578277194E-2, -9.33259480895457427372E-4};
constexpr double kNdtriP2[] = {3.23774891776946035970E0,  6.91522889068984211695E0,  3.93881025292474443415E0,
                               1.33303460815807542389E0,  2.01485389549179081538E-1, 1.23716634817820021358E-2,
                               3.01581553508235416007E-4, 2.65806974686737550832E-6, 6.23974539184983293730E-9};
constexpr double kNdtriQ2[] = {6.02427039364742014255E0,  3.67983563856160859403E0,  1.37702099489081330271E0,  2.16236993594496635890E-1,
                               1.34204006088543189037E-2, 3.28014464682127739104E-4, 2.89247864745380683936E-6, 6.79019408009981274425E-9};

struct Ndtri {
  static INLINE V run(V given, M& left) {
    left |= ~((M)(given > 0.0) & (M)(given < 1.0));
    const M high = (M)(given > 1.0 - 0.13533528323661269189);
    const V y = high ? 1.0 - given : given;
    const M tail = ~(M)(y > 0.13533528323661269189) & ~left;
    const V v = y - 0.5, v2 = v * v;
    V x = (v + v * (v2 * poly(v2, kNdtriP0) / monic(v2, kNdtriQ0))) * 2.506628274631000502415765284811045253007;
    if (any(tail)) {
      const V t = root(-2.0 * c_log(y, tail)), first = t - c_log(t, tail) / t, z = 1.0 / t;
      V n = poly(z, kNdtriP1), d = monic(z, kNdtriQ1);
      const M deep = tail & ~(M)(t < 8.0);
      if (any(deep)) {
        n = deep ? poly(z, kNdtriP2) : n;
        d = deep ? monic(z, kNdtriQ2) : d;
      }
      const V found = first - z * n / d;
      x = tail ? flipped(found, ~high) : x;
    }
    return x;
  }
};

// ---- The loops -------------------------------------------------------------

template <class F>
int loop(const double* x, int n, double* out, int* open) {
  int count = 0;
  for (int i = 0; i < n; i += kLanes) {
    const int here = n - i < kLanes ? n - i : kLanes;
    double last[kLanes] = {};
    if (here < kLanes) std::memcpy(last, x + i, static_cast<std::size_t>(here) * sizeof(double));
    const V v = load(here < kLanes ? last : x + i);
    M left = (M)(v != v);
    const V y = F::run(v, left);
    for (unsigned m = bits(left) & ((1u << here) - 1); m; m &= m - 1) open[count++] = i + __builtin_ctz(m);
    if (here == kLanes) {
      store(out + i, y);
    } else {
      store(last, y);
      std::memcpy(out + i, last, static_cast<std::size_t>(here) * sizeof(double));
    }
  }
  return count;
}

}  // namespace

SpecialLoop SPECIAL_LOOP(const char* name) {
  static constexpr struct {
    const char* name;
    SpecialLoop run;
  } kAll[] = {{"erf", &loop<Erf>}, {"erfc", &loop<Erfc>}, {"ndtr", &loop<Ndtr>}, {"expit", &loop<Expit>},
              {"gammaln", &loop<Gammaln>}, {"psi", &loop<Psi>}, {"j0", &loop<J0>}, {"ndtri", &loop<Ndtri>}};
  for (const auto& one : kAll)
    if (std::strcmp(one.name, name) == 0) return one.run;
  return nullptr;
}

}  // namespace turbosci
