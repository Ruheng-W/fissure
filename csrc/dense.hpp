// Dense binary64 algebra. Every output element adds its terms in row order with
// fused steps, so the bits are the same for every vector width, tile shape and
// number of threads.
#pragma once
#include "base.hpp"

namespace fissure {

// Rows and columns of one micro tile; its sums fill the registers.
#if defined(__AVX512F__)
constexpr i64 kStrip = 8, kVectors = 3;
#elif defined(__AVX2__)
constexpr i64 kStrip = 4, kVectors = 3;
#else
constexpr i64 kStrip = 4, kVectors = 4;
#endif
constexpr i64 kBlock = kVectors * kNative;
static_assert(kBlock % kStrip == 0);

namespace detail {
// c[r][:] += sum_h a[h][r] * b[h][:] for kStrip rows r of kBlock columns.
inline void tile(const double* a, const double* b, i64 depth, double* c, i64 stride) {
  vdouble s[kStrip][kVectors];
#pragma GCC unroll 8
  for (int r = 0; r < kStrip; ++r) {
#pragma GCC unroll 4
    for (int q = 0; q < kVectors; ++q) s[r][q] = *reinterpret_cast<const vdoubleu*>(c + r * stride + q * kNative);
  }
  for (i64 h = 0; h < depth; ++h) {
    vdouble v[kVectors];
#pragma GCC unroll 4
    for (int q = 0; q < kVectors; ++q) v[q] = *reinterpret_cast<const vdoubleu*>(b + h * kBlock + q * kNative);
#pragma GCC unroll 8
    for (int r = 0; r < kStrip; ++r) {
      const vdouble f = vsplat(a[h * kStrip + r]);
#pragma GCC unroll 4
      for (int q = 0; q < kVectors; ++q) s[r][q] = vfused(f, v[q], s[r][q]);
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < kStrip; ++r) {
#pragma GCC unroll 4
    for (int q = 0; q < kVectors; ++q) *reinterpret_cast<vdoubleu*>(c + r * stride + q * kNative) = s[r][q];
  }
}

// Columns [first, first + kBlock) of an m x d table, zero-padded.
inline void pack(const double* x, i64 m, i64 d, i64 first, double* out) {
  const i64 have = std::min(kBlock, d - first);
  for (i64 h = 0; h < m; ++h) {
    const double* row = x + h * d + first;
    for (i64 c = 0; c < have; ++c) out[h * kBlock + c] = row[c];
    for (i64 c = have; c < kBlock; ++c) out[h * kBlock + c] = 0.0;
  }
}

// Rows [first, first + kStrip) of an m x d table side by side, zero-padded.
inline void stand(const double* x, i64 m, i64 d, i64 first, double* out) {
  const i64 have = std::min(kStrip, m - first);
  for (i64 h = 0; h < d; ++h) {
    for (i64 r = 0; r < kStrip; ++r) out[h * kStrip + r] = r < have ? x[(first + r) * d + h] : 0.0;
  }
}
}  // namespace detail

inline i64 tile_rows(i64 d) { return std::max<i64>(64, std::min<i64>(4096, (i64{1} << 22) / (8 * std::max<i64>(1, d)))); }

// s += sum_i z_i z_i^T over n rows supplied by load(begin, end, out).
// s is d x d, symmetric, and may already hold a partial sum. `effort` is the
// work of loading one row, when that is more than d.
template <class Load>
void add_scatter(i64 n, i64 d, Load&& load, double* s, int threads, i64 effort = 0) {
  const i64 rows = std::min(n, tile_rows(d));
  const i64 blocks = (d + kBlock - 1) / kBlock;
  const i64 strips = kBlock / kStrip;
  const i64 wide = blocks * kBlock;
  Buffer<double> x(rows * d), columns(rows * wide), out(wide * wide);
  for (i64 i = 0; i < d; ++i) std::copy(s + i * d + i, s + i * d + d, out.data() + i * wide + i);
  for (i64 i0 = 0; i0 < n; i0 += rows) {
    const i64 m = std::min(rows, n - i0);
    parallel_for(m, std::max<i64>(1, 65536 / std::max({i64{1}, d, effort})), threads,
                 [&](i64 a, i64 b, int) { load(i0 + a, i0 + b, x.data() + a * d); });
    const int team = threads_for(m * d * d / 2, 1 << 20, threads);
    Pool::instance().run(blocks, team, [&](i64 b, int) { detail::pack(x.data(), m, d, b * kBlock, columns.data() + b * m * kBlock); });
    // One task per block row of the upper triangle.
    Pool::instance().run(blocks, team, [&](i64 a, int) {
      std::vector<double> strip(static_cast<std::size_t>(m * kStrip));
      const double* left = columns.data() + a * m * kBlock;
      for (i64 q = 0; q < strips; ++q) {
        for (i64 h = 0; h < m; ++h) {
          for (i64 r = 0; r < kStrip; ++r) strip[static_cast<std::size_t>(h * kStrip + r)] = left[h * kBlock + q * kStrip + r];
        }
        double* c = out.data() + (a * kBlock + q * kStrip) * wide;
        for (i64 b = a; b < blocks; ++b) detail::tile(strip.data(), columns.data() + b * m * kBlock, m, c + b * kBlock, wide);
      }
    });
  }
  for (i64 i = 0; i < d; ++i) {
    for (i64 j = i; j < d; ++j) s[i * d + j] = s[j * d + i] = out[i * wide + j];
  }
}

// The right-hand factor of x (m x d) @ w (d x p), packed once for all callers.
class RightFactor {
 public:
  RightFactor(const double* w, i64 d, i64 p, int threads = 1) : d_(d), p_(p), blocks_((p + kBlock - 1) / kBlock), pack_(blocks_ * d * kBlock) {
    parallel_for(blocks_, 1, threads_for(d * p, i64{1} << 15, threads), [&](i64 a, i64 b, int) {
      for (i64 q = a; q < b; ++q) detail::pack(w, d_, p_, q * kBlock, pack_.data() + q * d_ * kBlock);
    });
  }
  void multiply(const double* x, i64 m, double* out) const {
    std::vector<double> strip(static_cast<std::size_t>(d_ * kStrip));
    for (i64 i = 0; i < m; i += kStrip) {
      detail::stand(x, m, d_, i, strip.data());
      for (i64 b = 0; b < blocks_; ++b) {
        double c[kStrip * kBlock] = {};
        detail::tile(strip.data(), pack_.data() + b * d_ * kBlock, d_, c, kBlock);
        const i64 width = std::min(kBlock, p_ - b * kBlock);
        for (i64 r = 0; r < std::min(kStrip, m - i); ++r) std::copy_n(c + r * kBlock, width, out + (i + r) * p_ + b * kBlock);
      }
    }
  }

 private:
  i64 d_, p_, blocks_;
  Buffer<double> pack_;
};

// Rows y (n x d) standing side by side, packed once: the right factor of x y'.
class RowFactor {
 public:
  template <class Load>  // load(begin, end, out) supplies rows
  RowFactor(i64 n, i64 d, Load&& load, int threads) : n_(n), d_(d), blocks_((n + kBlock - 1) / kBlock), pack_(blocks_ * d * kBlock) {
    parallel_for(blocks_, 1, threads_for(n * d, i64{1} << 15, threads), [&](i64 lo, i64 hi, int) {
      std::vector<double> y(static_cast<std::size_t>(kBlock * d));
      for (i64 b = lo; b < hi; ++b) {
        const i64 first = b * kBlock, have = std::min(kBlock, n_ - first);
        load(first, first + have, y.data());
        double* out = pack_.data() + b * d_ * kBlock;
        for (i64 h = 0; h < d_; ++h) {
          for (i64 c = 0; c < kBlock; ++c) out[h * kBlock + c] = c < have ? y[static_cast<std::size_t>(c * d_ + h)] : 0.0;
        }
      }
    });
  }
  // Products of m rows x with the first `columns` rows; returns the row length
  // of the result, `columns` rounded up to whole blocks but at most n.
  i64 multiply(const double* x, i64 m, double* out, i64 columns) const {
    const i64 blocks = (columns + kBlock - 1) / kBlock, wide = std::min(n_, blocks * kBlock);
    std::vector<double> strip(static_cast<std::size_t>(d_ * kStrip));
    for (i64 i = 0; i < m; i += kStrip) {
      detail::stand(x, m, d_, i, strip.data());
      for (i64 b = 0; b < blocks; ++b) {
        double c[kStrip * kBlock] = {};
        detail::tile(strip.data(), pack_.data() + b * d_ * kBlock, d_, c, kBlock);
        const i64 width = std::min(kBlock, wide - b * kBlock);
        for (i64 r = 0; r < std::min(kStrip, m - i); ++r) std::copy_n(c + r * kBlock, width, out + (i + r) * wide + b * kBlock);
      }
    }
    return wide;
  }

 private:
  i64 n_, d_, blocks_;
  Buffer<double> pack_;
};

inline void transpose(const double* a, i64 m, i64 n, double* out, int threads) {
  constexpr i64 kTile = 32;
  parallel_for(n, kTile, threads_for(m * n, i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
    for (i64 i0 = 0; i0 < m; i0 += kTile) {
      for (i64 j = lo; j < hi; ++j) {
        for (i64 i = i0; i < std::min(m, i0 + kTile); ++i) out[j * m + i] = a[i * n + j];
      }
    }
  });
}

// out (m x n) = x y' for rows x (m x d) and y (n x d).
inline void cross(const double* x, i64 m, const double* y, i64 n, i64 d, double* out, int threads) {
  const RowFactor right(n, d, [&](i64 a, i64 b, double* to) { std::copy(y + a * d, y + b * d, to); }, threads);
  parallel_for(m, kStrip * 4, threads_for(m * n * d, i64{1} << 18, threads), [&](i64 a, i64 b, int) { right.multiply(x + a * d, b - a, out + a * n, n); });
}

inline void product(const double* x, i64 m, i64 d, const double* w, i64 p, double* out, int threads) {
  const RightFactor right(w, d, p, threads);
  const i64 grain = std::max(kStrip, (i64{1} << 18) / std::max<i64>(1, d * p) / kStrip * kStrip);
  parallel_for(m, grain, threads, [&](i64 a, i64 b, int) { right.multiply(x + a * d, b - a, out + a * p); });
}

// Cholesky factor L of a symmetric positive definite matrix A = L L^T, kept in
// the layout in which it is applied: for every panel of rows of L what lies to
// the left of its own triangle, then the inverse of that triangle.
class Factor {
 public:
  // Reads the lower triangle of a (d x d).
  Factor(const double* a, i64 d, int threads) : d_(d), panels_((d + kPanel - 1) / kPanel), pack_(kPanel * kPanel * panels_ * (panels_ + 1) / 2) {
    const i64 wide = panels_ * kPanel;
    Buffer<double> done(wide * wide);  // solved rows, negated, a strip at a time
    auto strip = [&](i64 row) { return done.data() + row * wide; };
    auto load = [&](i64 row, i64 count, i64 first, double* y) {
      for (i64 r = 0; r < count; ++r) {
        for (i64 c = 0; c < kPanel; ++c) y[r * kPanel + c] = row + r < d && first + c < d ? a[(row + r) * d + first + c] : 0.0;
      }
    };
    for (i64 p = 0; p < panels_; ++p) {
      const i64 first = p * kPanel;
      for (i64 b = 0; b < kPanel; b += kBlock) {
        double* out = at(p, b);
        for (i64 h = 0; h < first; ++h) {
          for (i64 c = 0; c < kBlock; ++c) out[h * kBlock + c] = -strip((first + b + c) / kStrip * kStrip)[h * kStrip + c % kStrip];
        }
      }
      double t[kPanel * kPanel];
      load(first, kPanel, first, t);
      for (i64 r = 0; r < kPanel; r += kStrip) {
        for (i64 b = 0; b < kPanel; b += kBlock) detail::tile(strip(first + r), at(p, b), first, t + r * kPanel + b, kPanel);
      }
      for (i64 c = d - first; c < kPanel; ++c) t[c * kPanel + c] = 1.0;
      if (!invert(t)) return;
      for (i64 b = 0; b < kPanel; b += kBlock) {
        for (i64 h = 0; h < kPanel; ++h) {
          for (i64 c = 0; c < kBlock; ++c) at(p, b)[(first + h) * kBlock + c] = h <= b + c ? t[(b + c) * kPanel + h] : 0.0;
        }
      }
      const i64 below = (wide - first - kPanel) / kStrip;
      parallel_for(below, std::max<i64>(1, (i64{1} << 17) / ((first + kPanel) * kPanel * kStrip)), threads, [&](i64 lo, i64 hi, int) {
        for (i64 q = lo; q < hi; ++q) {
          const i64 row = first + kPanel + q * kStrip;
          double y[kStrip * kPanel];
          load(row, kStrip, first, y);
          eliminate(p, strip(row), y);
        }
      });
    }
    valid_ = true;
  }
  bool valid() const { return valid_; }

  // x <- x L^-T for m rows of length d: then |x|^2 is the old x A^-1 x^T.
  void solve(double* x, i64 m) const {
    std::vector<double> done(static_cast<std::size_t>(panels_ * kPanel * kStrip));
    for (i64 i = 0; i < m; i += kStrip) {
      const i64 rows = std::min(kStrip, m - i);
      for (i64 p = 0; p < panels_; ++p) {
        const i64 first = p * kPanel, columns = std::min(kPanel, d_ - first);
        double y[kStrip * kPanel] = {};
        for (i64 r = 0; r < rows; ++r) std::copy_n(x + (i + r) * d_ + first, columns, y + r * kPanel);
        eliminate(p, done.data(), y);
        for (i64 r = 0; r < rows; ++r) std::copy_n(y + r * kPanel, columns, x + (i + r) * d_ + first);
      }
    }
  }

 private:
  static constexpr i64 kPanel = 24;  // a multiple of every tile, fixed for equal bits
  static_assert(kPanel % kBlock == 0 && kPanel % kStrip == 0);

  double* at(i64 p, i64 b) { return pack_.data() + kPanel * kPanel * p * (p + 1) / 2 + b * (p + 1) * kPanel; }
  const double* at(i64 p, i64 b) const { return const_cast<Factor*>(this)->at(p, b); }

  // Solve kStrip rows y of panel p and append them, negated, to `done`.
  void eliminate(i64 p, double* done, double* y) const {
    const i64 first = p * kPanel;
    double own[kPanel * kStrip], out[kStrip * kPanel] = {};
    for (i64 b = 0; b < kPanel; b += kBlock) detail::tile(done, at(p, b), first, y + b, kPanel);
    for (i64 h = 0; h < kPanel; ++h) {
      for (i64 r = 0; r < kStrip; ++r) own[h * kStrip + r] = y[r * kPanel + h];
    }
    for (i64 b = 0; b < kPanel; b += kBlock) detail::tile(own, at(p, b) + first * kBlock, kPanel, out + b, kPanel);
    std::copy(out, out + kStrip * kPanel, y);
    for (i64 h = 0; h < kPanel; ++h) {
      for (i64 r = 0; r < kStrip; ++r) done[(first + h) * kStrip + r] = -y[r * kPanel + h];
    }
  }

  // Replace a small matrix by the inverse of its lower factor.
  static bool invert(double* t) {
    for (i64 j = 0; j < kPanel; ++j) {
      double* row = t + j * kPanel;
      for (i64 i = 0; i <= j; ++i) {
        double s = row[i];
        for (i64 h = 0; h < i; ++h) s -= row[h] * t[i * kPanel + h];
        if (i < j) {
          row[i] = s / t[i * kPanel + i];
        } else {
          if (!(s > 0.0)) return false;
          row[j] = std::sqrt(s);
        }
      }
    }
    for (i64 j = 0; j < kPanel; ++j) {
      double* row = t + j * kPanel;
      const double pivot = 1.0 / row[j];
      for (i64 i = 0; i < j; ++i) {
        double s = 0.0;
        for (i64 h = i; h < j; ++h) s += row[h] * t[h * kPanel + i];
        row[i] = -s * pivot;
      }
      row[j] = pivot;
    }
    return true;
  }

  i64 d_, panels_;
  bool valid_ = false;
  Buffer<double> pack_;
};

}  // namespace fissure
