// Spectra of symmetric matrices, thin singular decompositions of small tables,
// and the directions in which a set of rows varies.
#pragma once
#include "dense.hpp"

namespace fissure {

namespace detail {

// row -= p w + q v elementwise; returns the new row times u in eight lanes.
inline double shear(double* row, double p, const double* w, double q, const double* v, const double* u, i64 n) {
  vdouble8 acc{};
  i64 j = 0;
  for (; j + 8 <= n; j += 8) {
    vdouble8u& r = *reinterpret_cast<vdouble8u*>(row + j);
    r -= p * *reinterpret_cast<const vdouble8u*>(w + j) + q * *reinterpret_cast<const vdouble8u*>(v + j);
    acc += r * *reinterpret_cast<const vdouble8u*>(u + j);
  }
  double s = sum8(acc);
  for (; j < n; ++j) {
    row[j] -= p * w[j] + q * v[j];
    s += row[j] * u[j];
  }
  return s;
}

// Householder reduction of a symmetric matrix to tridiagonal form. Row k keeps
// reflector k behind its diagonal: H_k = I - v v' / half[k]. The rank-two
// update of one step and the product of the next share one pass over memory.
inline void tridiagonal(double* a, i64 m, double* diag, double* off, double* half, int threads) {
  const std::size_t n = static_cast<std::size_t>(m);
  std::vector<double> v[2] = {std::vector<double>(n, 0.0), std::vector<double>(n, 0.0)};
  std::vector<double> w[2] = {std::vector<double>(n, 0.0), std::vector<double>(n, 0.0)};
  Pool::instance().team(threads_for(m * m, i64{1} << 16, threads), [&](int rank, int size, Barrier& barrier) {
    for (i64 k = 0; k < m; ++k) {
      const double *v0 = v[k & 1].data(), *w0 = w[k & 1].data();
      double *v1 = v[1 - (k & 1)].data(), *w1 = w[1 - (k & 1)].data();
      const i64 first = k + 1, left = m - first;
      if (!rank) {
        double* row = a + k * m;
        for (i64 j = k; j < m; ++j) row[j] -= v0[k] * w0[j] + w0[k] * v0[j];
        diag[k] = row[k];
        half[k] = 0.0;
        if (left) {
          const double alpha = row[first], rest = squared_norm(row + first + 1, left - 1);
          off[k] = alpha;
          std::copy(row + first, row + m, v1 + first);
          if (rest > 0.0) {
            const double beta = alpha > 0.0 ? -std::sqrt(alpha * alpha + rest) : std::sqrt(alpha * alpha + rest);
            v1[first] = row[first] = alpha - beta;
            half[k] = beta * (beta - alpha);
            off[k] = beta;
          } else {
            std::fill(v1 + first, v1 + m, 0.0);
          }
        }
      }
      if (!left) break;
      barrier.wait();
      for (i64 i = first + left * rank / size; i < first + left * (rank + 1) / size; ++i) {
        w1[i] = shear(a + i * m + first, v0[i], w0 + first, w0[i], v0 + first, v1 + first, left);
      }
      barrier.wait();
      if (!rank && half[k] > 0.0) {
        for (i64 i = first; i < m; ++i) w1[i] /= half[k];
        const double along = 0.5 * dot(v1 + first, w1 + first, left) / half[k];
        for (i64 i = first; i < m; ++i) w1[i] -= along * v1[i];
      }
    }
  });
}

// Implicit QL on a tridiagonal matrix with diagonal d and off-diagonal e.
// rotate(i, c, s) sees every plane rotation of rows i and i + 1 in turn.
template <class Rotate>
void implicit_ql(double* d, double* e, i64 m, Rotate&& rotate) {
  if (m) e[m - 1] = 0.0;
  for (i64 l = 0; l < m; ++l) {
    for (;;) {
      i64 q = l;
      for (; q + 1 < m; ++q) {
        if (std::fabs(e[q]) <= kEps * (std::fabs(d[q]) + std::fabs(d[q + 1]))) break;
      }
      if (q == l) break;
      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[q] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
      double s = 1.0, c = 1.0, p = 0.0;
      i64 i = q - 1;
      for (; i >= l; --i) {
        const double f = s * e[i], b = c * e[i];
        e[i + 1] = r = std::sqrt(f * f + g * g);
        if (r == 0.0) {
          d[i + 1] -= p;
          e[q] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        rotate(i, c, s);
      }
      if (r == 0.0 && i >= l) continue;
      d[l] -= p;
      e[l] = g;
      e[q] = 0.0;
    }
  }
}

}  // namespace detail

// Ascending eigenvalues of a symmetric matrix (m x m), which is destroyed.
// With `vectors`, row i of that m x m table receives the i-th eigenvector.
inline void symmetric_eigen(double* a, i64 m, double* value, double* vectors, int threads) {
  if (!m) return;
  double largest = 0.0;
  for (i64 i = 0; i < m * m; ++i) largest = std::max(largest, std::fabs(a[i]));
  if (largest > 0.0) {
    for (i64 i = 0; i < m * m; ++i) a[i] /= largest;
  }
  const std::size_t n = static_cast<std::size_t>(m);
  std::vector<double> diag(n), off(n, 0.0), half(n);
  detail::tridiagonal(a, m, diag.data(), off.data(), half.data(), threads);
  Buffer<double> z;
  if (!vectors) {
    detail::implicit_ql(diag.data(), off.data(), m, [](i64, double, double) {});
  } else {
    z.reset(m * m);
    for (i64 i = 0; i < m; ++i) z[i * m + i] = 1.0;
    // Record the rotations and replay them on narrow columns, side by side.
    struct Rotation {
      i64 row;
      double c, s;
    };
    std::vector<Rotation> log;
    auto replay = [&] {
      const i64 grain = std::max<i64>(64, (i64{1} << 18) / static_cast<i64>(log.size() + 1));
      parallel_for(m, grain, threads, [&](i64 lo, i64 hi, int) {
        for (const Rotation& q : log) {
          double *x = z.data() + q.row * m, *y = x + m;
          for (i64 k = lo; k < hi; ++k) {
            const double f = y[k];
            y[k] = q.s * x[k] + q.c * f;
            x[k] = q.c * x[k] - q.s * f;
          }
        }
      });
      log.clear();
    };
    detail::implicit_ql(diag.data(), off.data(), m, [&](i64 i, double c, double s) {
      log.push_back({i, c, s});
      if (log.size() == std::size_t{1} << 18) replay();
    });
    replay();
    parallel_for(m, std::max<i64>(1, (i64{1} << 16) / (m * m)), threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) {
        for (i64 k = m - 1; k-- > 0;) {
          if (!(half[static_cast<std::size_t>(k)] > 0.0)) continue;
          double* x = z.data() + i * m + k + 1;
          const double* v = a + k * m + k + 1;
          const double along = dot(x, v, m - k - 1) / half[static_cast<std::size_t>(k)];
          for (i64 j = 0; j < m - k - 1; ++j) x[j] -= along * v[j];
        }
      }
    });
  }
  const std::vector<double>& d = diag;
  std::vector<i64> order(n);
  std::iota(order.begin(), order.end(), i64{0});
  std::stable_sort(order.begin(), order.end(), [&](i64 x, i64 y) { return d[static_cast<std::size_t>(x)] < d[static_cast<std::size_t>(y)]; });
  for (i64 i = 0; i < m; ++i) {
    value[i] = d[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] * largest;
    if (vectors) std::copy_n(z.data() + order[static_cast<std::size_t>(i)] * m, m, vectors + i * m);
  }
}

// t (m x n) = u diag(s) v by one-sided Jacobi rotations of its shorter side.
// s descends; directions that vanish to working precision are left out. u is
// m x r, v is r x n; returns r <= min(m, n). Sized for min(m, n) directions.
inline i64 thin_svd(const double* t, i64 m, i64 n, double* u, double* s, double* v, int threads) {
  const bool tall = m > n;
  const i64 side = std::min(m, n), wide = std::max(m, n);
  if (!side) return 0;
  Buffer<double> x(side * wide), j(side * side);
  for (i64 r = 0; r < side; ++r) {
    j[r * side + r] = 1.0;
    for (i64 c = 0; c < wide; ++c) x[r * wide + c] = tall ? t[c * n + r] : t[r * n + c];
  }
  // A tournament: every row meets every other once per sweep, and the pairs of
  // one round are independent.
  const i64 seats = side + side % 2;
  std::vector<i64> seat(static_cast<std::size_t>(seats));
  std::iota(seat.begin(), seat.end(), i64{0});
  std::vector<double> cosine(static_cast<std::size_t>(seats / 2));
  const double tolerance = kEps * std::sqrt(static_cast<double>(wide));
  const i64 grain = std::max<i64>(1, (i64{1} << 15) / wide);
  // A row this short is left out in the end. Its square may underflow: too
  // short to turn, it would never become orthogonal.
  double top = 0.0;
  for (i64 r = 0; r < side; ++r) top = std::max(top, squared_norm(x.data() + r * wide, wide));
  const double none = kEps * kEps * top;
  for (double worst = side > 1 ? kInf : 0.0; worst > tolerance;) {
    double sweep = 0.0;
    for (i64 round = 0; round + 1 < seats; ++round) {
      parallel_for(seats / 2, grain, threads, [&](i64 lo, i64 hi, int) {
        for (i64 g = lo; g < hi; ++g) {
          const i64 a = seat[static_cast<std::size_t>(g)], b = seat[static_cast<std::size_t>(seats - 1 - g)];
          const i64 p = std::min(a, b), q = std::max(a, b);
          double& found = cosine[static_cast<std::size_t>(g)] = 0.0;
          if (q >= side) continue;
          double *xp = x.data() + p * wide, *xq = x.data() + q * wide;
          const double alpha = squared_norm(xp, wide), beta = squared_norm(xq, wide), gamma = dot(xp, xq, wide);
          if (gamma == 0.0 || alpha <= none || beta <= none) continue;
          found = std::fabs(gamma) / (std::sqrt(alpha) * std::sqrt(beta));
          if (found <= tolerance) continue;
          const double zeta = (beta - alpha) / (2.0 * gamma);
          const double tangent = (zeta >= 0.0 ? 1.0 : -1.0) / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
          const double c = 1.0 / std::sqrt(1.0 + tangent * tangent), sine = c * tangent;
          auto turn = [&](double* y, double* z, i64 length) {
            for (i64 k = 0; k < length; ++k) {
              const double f = y[k];
              y[k] = c * f - sine * z[k];
              z[k] = sine * f + c * z[k];
            }
          };
          turn(xp, xq, wide);
          turn(j.data() + p * side, j.data() + q * side, side);
        }
      });
      for (double c : cosine) sweep = std::max(sweep, c);
      std::rotate(seat.begin() + 1, seat.end() - 1, seat.end());
    }
    if (!(sweep < worst) && worst < std::sqrt(kEps)) break;  // only rounding is left
    worst = sweep;
  }
  std::vector<double> length(static_cast<std::size_t>(side));
  for (i64 r = 0; r < side; ++r) length[static_cast<std::size_t>(r)] = std::sqrt(squared_norm(x.data() + r * wide, wide));
  std::vector<i64> order(static_cast<std::size_t>(side));
  std::iota(order.begin(), order.end(), i64{0});
  std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return length[static_cast<std::size_t>(a)] > length[static_cast<std::size_t>(b)]; });
  const double least = kEps * length[static_cast<std::size_t>(order[0])];
  i64 rank = 0;
  while (rank < side && length[static_cast<std::size_t>(order[static_cast<std::size_t>(rank)])] > least) ++rank;
  for (i64 r = 0; r < rank; ++r) {
    const i64 from = order[static_cast<std::size_t>(r)];
    s[r] = length[static_cast<std::size_t>(from)];
    const double *long_side = x.data() + from * wide, *short_side = j.data() + from * side;
    for (i64 c = 0; c < n; ++c) v[r * n + c] = tall ? short_side[c] : long_side[c] / s[r];
    for (i64 i = 0; i < m; ++i) u[i * rank + r] = tall ? long_side[i] / s[r] : short_side[i];
  }
  return rank;
}

namespace detail {

// Upper factor R (w x w) of the rows seen so far, one batch after another.
class Triangle {
 public:
  explicit Triangle(i64 w) : w_(w), r_(w * w) {}
  void add(const double* rows, i64 m, int threads = 1) {
    if (m <= 0) return;
    const i64 n = has_r_ ? w_ + m : m;
    Buffer<double> c(w_ * n);
    parallel_for(w_, 8, threads, [&](i64 lo, i64 hi, int) {
      for (i64 j = lo; j < hi; ++j) {
        double* col = c.data() + j * n;
        if (has_r_) {
          for (i64 i = 0; i <= j; ++i) col[i] = r_[i * w_ + j];
          for (i64 i = j + 1; i < w_; ++i) col[i] = 0.0;
          for (i64 i = 0; i < m; ++i) col[w_ + i] = rows[i * w_ + j];
        } else {
          for (i64 i = 0; i < m; ++i) col[i] = rows[i * w_ + j];
        }
      }
    });
    constexpr i64 kPanel = 32;
    for (i64 j0 = 0; j0 < w_; j0 += kPanel) {
      const i64 p = std::min(kPanel, w_ - j0);
      const i64 len = n - j0;
      if (len <= 0) {
        for (i64 j = j0; j < w_; ++j) std::fill_n(r_.data() + j * w_, w_, 0.0);
        break;
      }
      Buffer<double> Y(p * len);
      std::vector<double> tau(static_cast<std::size_t>(p), 0.0);
      std::vector<double> T(static_cast<std::size_t>(p * p), 0.0);
      i64 actual_p = 0;
      for (i64 k = 0; k < p; ++k) {
        const i64 j = j0 + k;
        if (j >= n) break;
        ++actual_p;
        double* v = c.data() + j * n + j0;
        const double alpha = v[k];
        const double rest = (k + 1 < len) ? squared_norm(v + k + 1, len - k - 1) : 0.0;
        double* yk = Y.data() + k * len;
        if (rest > 0.0) {
          const double beta = alpha > 0.0 ? -std::sqrt(alpha * alpha + rest) : std::sqrt(alpha * alpha + rest);
          const double lead = alpha - beta;
          yk[k] = 1.0;
          for (i64 i = k + 1; i < len; ++i) yk[i] = v[i] / lead;
          tau[static_cast<std::size_t>(k)] = (beta - alpha) / beta;
          v[k] = beta;
          for (i64 q = k + 1; q < p; ++q) {
            double* u = c.data() + (j0 + q) * n + j0;
            const double along = tau[static_cast<std::size_t>(k)] * dot(yk + k, u + k, len - k);
            for (i64 i = k; i < len; ++i) u[i] -= along * yk[i];
          }
          // Build compact upper-triangular WY factor T (col k).
          const double tk = tau[static_cast<std::size_t>(k)];
          T[static_cast<std::size_t>(k * p + k)] = tk;
          if (k > 0) {
            double proj[kPanel];
            for (i64 r = 0; r < k; ++r) proj[r] = dot(Y.data() + r * len + k, yk + k, len - k);
            for (i64 r = 0; r < k; ++r) {
              double s = 0.0;
              for (i64 q = r; q < k; ++q) s += T[static_cast<std::size_t>(r * p + q)] * proj[q];
              T[static_cast<std::size_t>(r * p + k)] = -tk * s;
            }
          }
        }
      }
      const i64 trail = w_ - (j0 + p);
      if (trail > 0 && actual_p > 0) {
        parallel_for(trail, 8, threads_for(trail * len * actual_p, i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
          double g[kPanel], wv[kPanel];
          for (i64 q = lo; q < hi; ++q) {
            double* u = c.data() + (j0 + p + q) * n + j0;
            for (i64 r = 0; r < actual_p; ++r) g[r] = dot(Y.data() + r * len + r, u + r, len - r);
            for (i64 r = 0; r < actual_p; ++r) {
              double s = 0.0;
              for (i64 col = 0; col <= r; ++col) s += T[static_cast<std::size_t>(col * p + r)] * g[col];
              wv[r] = s;
            }
            for (i64 r = 0; r < actual_p; ++r) {
              const double wr = wv[r];
              if (wr == 0.0) continue;
              const double* yr = Y.data() + r * len;
              for (i64 i = r; i < len; ++i) u[i] -= wr * yr[i];
            }
          }
        });
      }
      for (i64 k = 0; k < p; ++k) {
        const i64 row = j0 + k;
        double* dst = r_.data() + row * w_;
        std::fill_n(dst, row, 0.0);
        if (row < n) {
          for (i64 col = row; col < w_; ++col) dst[col] = c[col * n + row];
        } else {
          std::fill_n(dst + row, w_ - row, 0.0);
        }
      }
    }
    has_r_ = true;
  }
  const double* data() const { return r_.data(); }

 private:
  i64 w_;
  bool has_r_ = false;
  Buffer<double> r_;
};

// Given k orthonormal columns in Z (m x k, row-major), write an orthonormal
// basis for Z^perp (m x (m - k), row-major) into out_rows ((m - k) x m rows).
inline void orthogonal_complement(const double* z, i64 m, i64 k, double* out_rows, int threads) {
  const i64 rem = m - k;
  if (rem <= 0) return;
  if (k <= 0) {
    std::fill_n(out_rows, rem * m, 0.0);
    for (i64 i = 0; i < rem; ++i) out_rows[i * m + i] = 1.0;
    return;
  }
  Buffer<double> v(k * m);
  for (i64 j = 0; j < k; ++j) {
    for (i64 i = 0; i < m; ++i) v[j * m + i] = z[i * k + j];
  }
  std::vector<double> tau(static_cast<std::size_t>(k), 0.0);
  for (i64 j = 0; j < k; ++j) {
    double* vj = v.data() + j * m;
    const double alpha = vj[j];
    const double rest = (j + 1 < m) ? squared_norm(vj + j + 1, m - j - 1) : 0.0;
    if (rest > 0.0) {
      const double beta = alpha > 0.0 ? -std::sqrt(alpha * alpha + rest) : std::sqrt(alpha * alpha + rest);
      const double lead = alpha - beta;
      vj[j] = 1.0;
      for (i64 i = j + 1; i < m; ++i) vj[i] /= lead;
      tau[static_cast<std::size_t>(j)] = (beta - alpha) / beta;
      for (i64 q = j + 1; q < k; ++q) {
        double* u = v.data() + q * m;
        const double along = tau[static_cast<std::size_t>(j)] * dot(vj + j, u + j, m - j);
        for (i64 i = j; i < m; ++i) u[i] -= along * vj[i];
      }
    }
  }
  // Apply Q = H_0 H_1 ... H_{k-1} to canonical vectors e_k .. e_{m-1}.
  parallel_for(rem, 8, threads_for(rem * k * m, i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
    for (i64 r = lo; r < hi; ++r) {
      double* row = out_rows + r * m;
      std::fill_n(row, m, 0.0);
      row[k + r] = 1.0;
      for (i64 j = k; j-- > 0;) {
        const double tj = tau[static_cast<std::size_t>(j)];
        if (tj == 0.0) continue;
        const double* vj = v.data() + j * m;
        const double along = tj * dot(vj + j, row + j, m - j);
        for (i64 i = j; i < m; ++i) row[i] -= along * vj[i];
      }
    }
  });
}


struct PeelResult {
  std::vector<double> vals;  // kept squared singular values (not yet sorted)
  bool is_kept = false;      // true => basis_rows holds kept orthonormal rows; false => holds null orthonormal rows
  Buffer<double> basis_rows; // count x w, row-major
  i64 count = 0;
  bool ok = false;
};

// Recursively peel well-resolved strong blocks from an upper-triangular w x w
// matrix R without ever squaring away small singular values. Each recursion
// drops the spectral ceiling by <= eps^{1/4}, so <= 4 steps cover the entire
// IEEE-754 working precision range [least, s_max] for any spectrum (including
// float32 low-rank + duplicated genes, NMF factors, and multi-scale columns).
inline PeelResult peel_triangle(const double* R, i64 w, double least, int threads, int depth = 0) {
  PeelResult out;
  if (w <= 0) { out.ok = true; return out; }
  // Base case 1: small block -> exact thin_svd directly (zero approximation).
  if (w <= 256 || depth >= 5) {
    Buffer<double> u(w * w), v(w * w);
    std::vector<double> s(static_cast<std::size_t>(w));
    const i64 found = thin_svd(R, w, w, u.data(), s.data(), v.data(), threads);
    i64 kept = 0;
    while (kept < found && s[static_cast<std::size_t>(kept)] > least) ++kept;
    out.vals.resize(static_cast<std::size_t>(kept));
    for (i64 k = 0; k < kept; ++k) out.vals[static_cast<std::size_t>(k)] = s[static_cast<std::size_t>(k)] * s[static_cast<std::size_t>(k)];
    const i64 n_null = w - kept;
    if (kept <= n_null) {
      out.is_kept = true;
      out.count = kept;
      if (kept > 0) {
        out.basis_rows.reset(kept * w);
        std::copy_n(v.data(), kept * w, out.basis_rows.data());
      }
    } else {
      out.is_kept = false;
      out.count = n_null;
      if (n_null > 0) {
        Buffer<double> vt(w * std::max<i64>(1, kept));
        for (i64 i = 0; i < w; ++i) {
          for (i64 k = 0; k < kept; ++k) vt[i * kept + k] = v[k * w + i];
        }
        out.basis_rows.reset(n_null * w);
        orthogonal_complement(vt.data(), w, kept, out.basis_rows.data(), threads);
      }
    }
    out.ok = true;
    return out;
  }

  // Form G = R^T R and check well-resolved spectrum.
  Buffer<double> g(w * w), g_copy(w * w);
  add_scatter(w, w, [&](i64 lo, i64 hi, double* dst) { std::copy_n(R + lo * w, (hi - lo) * w, dst); }, g.data(), threads);
  std::copy_n(g.data(), w * w, g_copy.data());
  std::vector<double> eig(static_cast<std::size_t>(w));
  symmetric_eigen(g_copy.data(), w, eig.data(), nullptr, threads);
  g_copy.release();
  const double top = eig.back();
  if (!(top > least * least)) {
    // Entire block is below threshold!
    out.is_kept = true;
    out.count = 0;
    out.ok = true;
    return out;
  }
  i64 weak = 0;
  while (weak < w && eig[static_cast<std::size_t>(weak)] <= std::sqrt(kEps) * top) ++weak;
  const double least2 = least * least;

  // Base case 2: every direction in R is well-resolved by G = R^T R.
  if (weak == 0) {
    i64 n_null = 0;
    while (n_null < w && eig[static_cast<std::size_t>(n_null)] <= least2) ++n_null;
    out.vals.assign(eig.begin() + n_null, eig.end());
    out.is_kept = false;
    out.count = n_null;
    if (n_null > 0) {
      Buffer<double> vec(w * w);
      symmetric_eigen(g.data(), w, eig.data(), vec.data(), threads);
      out.basis_rows.reset(n_null * w);
      std::copy_n(vec.data(), n_null * w, out.basis_rows.data());
    }
    out.ok = true;
    return out;
  }
  if (weak >= w) return out;  // fallback

  // Recursive Schur-complement step: split R into s_dim strong + weak directions.
  Buffer<double> vec(w * w);
  symmetric_eigen(g.data(), w, eig.data(), vec.data(), threads);
  g.release();
  const i64 s_dim = w - weak;
  Buffer<double> P(w * w), A(w * w);
  parallel_for(w, 16, threads, [&](i64 lo, i64 hi, int) {
    for (i64 i = lo; i < hi; ++i) {
      double* row = P.data() + i * w;
      for (i64 q = 0; q < s_dim; ++q) row[q] = vec[(weak + q) * w + i];
      for (i64 q = 0; q < weak; ++q) row[s_dim + q] = vec[q * w + i];
    }
  });
  product(R, w, w, P.data(), w, A.data(), threads);
  Triangle tri_u(w);
  tri_u.add(A.data(), w, threads);
  A.release();
  P.release();
  const double* U = tri_u.data();
  for (i64 i = 0; i < s_dim; ++i) {
    if (std::fabs(U[i * w + i]) <= least) return out;
  }

  // Solve U_11 N = -U_12 (s_dim x weak) in parallel.
  Buffer<double> Nmat(s_dim * weak);
  parallel_for(weak, 16, threads, [&](i64 jlo, i64 jhi, int) {
    for (i64 i = s_dim; i-- > 0;) {
      const double diag = U[i * w + i];
      const double* urow = U + i * w;
      for (i64 j = jlo; j < jhi; ++j) {
        double rhs = -urow[s_dim + j];
        for (i64 k = i + 1; k < s_dim; ++k) rhs -= urow[k] * Nmat[k * weak + j];
        Nmat[i * weak + j] = rhs / diag;
      }
    }
  });

  // Helper to compute exact orthonormal Q_C = orth(V_strong - N * V_weak) (s_dim x w), strictly perp to W!
  auto build_qc = [&](Buffer<double>& Crows) -> bool {
    Crows.reset(s_dim * w);
    product(Nmat.data(), s_dim, weak, vec.data(), w, Crows.data(), threads);
    parallel_for(s_dim, 4, threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) {
        double* cr = Crows.data() + i * w;
        const double* vs = vec.data() + (weak + i) * w;
        for (i64 h = 0; h < w; ++h) cr[h] = vs[h] - cr[h];
      }
    });
    for (i64 i = 0; i < s_dim; ++i) {
      double* qi = Crows.data() + i * w;
      for (int pass = 0; pass < 2; ++pass) {
        for (i64 prev = 0; prev < i; ++prev) {
          const double* qp = Crows.data() + prev * w;
          const double c = dot(qp, qi, w);
          for (i64 h = 0; h < w; ++h) qi[h] -= c * qp[h];
        }
      }
      const double norm = std::sqrt(squared_norm(qi, w));
      if (norm <= kEps) return false;
      for (i64 h = 0; h < w; ++h) qi[h] /= norm;
    }
    return true;
  };

  // Shortcut: ||B||_F <= ||U_22||_F; if ||U_22||_F <= least, all weak directions are null!
  double u22_frob2 = 0.0;
  for (i64 i = 0; i < weak; ++i) {
    const double* urow = U + (s_dim + i) * w + (s_dim + i);
    u22_frob2 += squared_norm(urow, weak - i);
  }
  if (u22_frob2 <= least2) {
    out.vals.assign(eig.begin() + weak, eig.end());
    out.is_kept = true;
    out.count = s_dim;
    if (!build_qc(out.basis_rows)) return PeelResult{};
    out.ok = true;
    return out;
  }

  // Cholesky R_W^T R_W = I + N^T N = W^T W (well-conditioned: all eigenvalues >= 1).
  Buffer<double> Rw(weak * weak);
  add_scatter(s_dim, weak, [&](i64 lo, i64 hi, double* dst) {
    std::copy_n(Nmat.data() + lo * weak, (hi - lo) * weak, dst);
  }, Rw.data(), threads);
  for (i64 i = 0; i < weak; ++i) Rw[i * weak + i] += 1.0;
  for (i64 i = 0; i < weak; ++i) {
    double* ri = Rw.data() + i * weak;
    const double dval = ri[i];
    if (!(dval > 0.0)) return out;
    const double inv_d = 1.0 / std::sqrt(dval);
    ri[i] = 1.0 / inv_d;
    for (i64 j = i + 1; j < weak; ++j) ri[j] *= inv_d;
    const i64 rem = weak - (i + 1);
    if (rem > 0) {
      parallel_for(rem, 16, threads_for(rem * rem, i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
        for (i64 idx = lo; idx < hi; ++idx) {
          const i64 rr = i + 1 + idx;
          const double factor = ri[rr];
          double* dst = Rw.data() + rr * weak;
          for (i64 c = rr; c < weak; ++c) dst[c] -= factor * ri[c];
        }
      });
    }
  }

  // Solve B * R_W = U_22 (upper triangular, parallel across rows).
  Buffer<double> B(weak * weak);
  parallel_for(weak, 8, threads, [&](i64 ilo, i64 ihi, int) {
    for (i64 i = ilo; i < ihi; ++i) {
      double* brow = B.data() + i * weak;
      const double* urow = U + (s_dim + i) * w + s_dim;
      for (i64 j = 0; j < weak; ++j) {
        double rhs = (i <= j) ? urow[j] : 0.0;
        for (i64 k = i; k < j; ++k) rhs -= brow[k] * Rw[k * weak + j];
        brow[j] = rhs / Rw[j * weak + j];
      }
    }
  });

  // Recurse directly on B!
  PeelResult sub = peel_triangle(B.data(), weak, least, threads, depth + 1);
  if (!sub.ok) return out;
  B.release();

  // Combine exact kept singular values.
  out.vals = std::move(sub.vals);
  out.vals.insert(out.vals.end(), eig.begin() + weak, eig.end());

  // Lift sub.basis_rows (k x weak) into R^w via Q_W = W R_W^{-1}:
  // For each row v of sub.basis_rows: solve R_W y = v, then lifted = V_strong^T (N y) + V_weak^T y!
  // (Never allocates or orthonormalizes full w x weak W or Q_W!)
  auto lift_rows = [&](const double* sub_rows, i64 k, double* dst_rows) {
    if (k <= 0) return;
    // Solve R_W Y^T = sub_rows^T -> Y (k x weak, row-major).
    Buffer<double> Y(k * weak);
    parallel_for(k, 4, threads, [&](i64 rlo, i64 rhi, int) {
      for (i64 r = rlo; r < rhi; ++r) {
        const double* src = sub_rows + r * weak;
        double* y = Y.data() + r * weak;
        for (i64 j = weak; j-- > 0;) {
          double rhs = src[j];
          const double* rw_row = Rw.data() + j * weak;
          for (i64 c = j + 1; c < weak; ++c) rhs -= rw_row[c] * y[c];
          y[j] = rhs / rw_row[j];
        }
      }
    });
    // NY = Y * N^T (k x s_dim), then dst = NY * V_strong + Y * V_weak (k x w)!
    Buffer<double> N_t(weak * s_dim), NY(k * s_dim), part1(k * w);
    for (i64 i = 0; i < s_dim; ++i) {
      for (i64 j = 0; j < weak; ++j) N_t[j * s_dim + i] = Nmat[i * weak + j];
    }
    product(Y.data(), k, weak, N_t.data(), s_dim, NY.data(), threads);
    product(NY.data(), k, s_dim, vec.data() + weak * w, w, part1.data(), threads);
    product(Y.data(), k, weak, vec.data(), w, dst_rows, threads);
    parallel_for(k * w, 1024, threads, [&](i64 lo, i64 hi, int) {
      for (i64 idx = lo; idx < hi; ++idx) dst_rows[idx] += part1[idx];
    });
  };

  if (!sub.is_kept) {
    // sub.basis_rows holds n_null orthonormal null vectors of B -> lift directly as null vectors of R!
    out.is_kept = false;
    out.count = sub.count;
    if (sub.count > 0) {
      out.basis_rows.reset(sub.count * w);
      lift_rows(sub.basis_rows.data(), sub.count, out.basis_rows.data());
    }
    out.ok = true;
    return out;
  } else {
    // sub.basis_rows holds kept_sub orthonormal vectors in span(Q_W); combine with Q_C!
    const i64 total_kept = s_dim + sub.count;
    out.is_kept = true;
    out.count = total_kept;
    Buffer<double> qc;
    if (!build_qc(qc)) return PeelResult{};
    out.basis_rows.reset(total_kept * w);
    std::copy_n(qc.data(), s_dim * w, out.basis_rows.data());
    if (sub.count > 0) lift_rows(sub.basis_rows.data(), sub.count, out.basis_rows.data() + s_dim * w);
    out.ok = true;
    return out;
  }
}

// An orthonormal basis (r x d) of the span of m rows and their coordinates in
// it (m x r): block Gram-Schmidt, twice. A row whose remainder still shrinks at
// the second pass lies in the span already.
inline i64 row_basis(const double* x, i64 m, i64 d, double* basis, Buffer<double>& coordinate, int threads) {
  constexpr i64 kRows = 32;
  Buffer<double> l(m * m), work(kRows * d), back(kRows * d);
  i64 rank = 0;
  for (i64 i0 = 0; i0 < m; i0 += kRows) {
    const i64 have = std::min(kRows, m - i0), before = rank;
    std::copy_n(x + i0 * d, have * d, work.data());
    std::vector<double> size(static_cast<std::size_t>(have));
    for (int pass = 0; pass < 2 && before; ++pass) {
      parallel_for(have, 1, threads_for(have * before * d, i64{1} << 16, threads), [&](i64 a, i64 b, int) {
        for (i64 i = a; i < b; ++i) {
          double *w = work.data() + i * d, *y = back.data() + i * d;
          std::fill(y, y + d, 0.0);
          for (i64 q = 0; q < before; ++q) {
            const double c = dot(w, basis + q * d, d);
            l[(i0 + i) * m + q] += c;
            const double* e = basis + q * d;
            for (i64 h = 0; h < d; ++h) y[h] += c * e[h];
          }
          if (pass) size[static_cast<std::size_t>(i)] = std::sqrt(squared_norm(w, d));
          for (i64 h = 0; h < d; ++h) w[h] -= y[h];
        }
      });
    }
    for (i64 i = 0; i < have; ++i) {
      double* w = work.data() + i * d;
      double now = std::sqrt(squared_norm(w, d)), length = now;
      const double start_len = now;
      bool inside = rank == d || (before && !(now > 0.5 * size[static_cast<std::size_t>(i)]));
      for (int pass = 0; pass < 2 && rank > before && !inside; ++pass) {
        length = now;
        for (i64 q = before; q < rank; ++q) {
          const double* e = basis + q * d;
          const double c = dot(w, e, d);
          l[(i0 + i) * m + q] += c;
          for (i64 h = 0; h < d; ++h) w[h] -= c * e[h];
        }
        now = std::sqrt(squared_norm(w, d));
      }
      if (inside || !(now > 0.5 * length)) continue;
      if (before && !(now > 0.5 * start_len)) {
        for (int pass = 0; pass < 2; ++pass) {
          length = now;
          for (i64 q = 0; q < rank; ++q) {
            const double* e = basis + q * d;
            const double c = dot(w, e, d);
            l[(i0 + i) * m + q] += c;
            for (i64 h = 0; h < d; ++h) w[h] -= c * e[h];
          }
          now = std::sqrt(squared_norm(w, d));
        }
        if (!(now > 0.5 * length)) continue;
      }
      l[(i0 + i) * m + rank] = now;
      for (i64 h = 0; h < d; ++h) basis[rank * d + h] = w[h] / now;
      ++rank;
    }
  }
  coordinate.reset(std::max<i64>(1, m * rank));
  for (i64 i = 0; i < m; ++i) std::copy_n(l.data() + i * m, rank, coordinate.data() + i * rank);
  return rank;
}

}  // namespace detail

// Squared singular values, ascending, of n centred rows supplied by
// load(begin, end, out), without their null directions. Returns their number r.
// When r < d, `axes` receives r orthonormal directions as columns (d x r).
template <class Load>
i64 span(i64 n, i64 d, Load&& load, double* value, Buffer<double>& axes, int threads) {
  i64 m = n, wide = d;
  Buffer<double> basis, table;
  auto rows = [&](i64 a, i64 b, double* out) {
    if (!table.size()) load(a, b, out);
    else std::copy(table.data() + a * wide, table.data() + b * wide, out);
  };
  if (n <= d) {
    // Reflect the constant onto the first row, where centred rows leave
    // nothing, and express the others in their own span.
    Buffer<double> x(n * d);
    load(0, n, x.data());
    const double scale = std::sqrt(static_cast<double>(n)), pivot = 1.0 + scale;
    std::vector<double> g(static_cast<std::size_t>(d), 0.0);
    for (i64 i = 0; i < n; ++i) {
      const double w = i ? 1.0 : pivot;
      for (i64 h = 0; h < d; ++h) g[static_cast<std::size_t>(h)] += w * x[i * d + h];
    }
    const double half = scale * pivot;  // |w|^2 / 2
    for (i64 i = 1; i < n; ++i) {
      for (i64 h = 0; h < d; ++h) x[i * d + h] -= g[static_cast<std::size_t>(h)] / half;
    }
    m = n - 1;
    basis.reset(std::max<i64>(1, m * d));
    wide = detail::row_basis(x.data() + d, m, d, basis.data(), table, threads);
    if (!wide) return 0;
  }
  Buffer<double> gram(wide * wide), copy(wide * wide);
  add_scatter(m, wide, rows, gram.data(), threads);
  std::copy_n(gram.data(), wide * wide, copy.data());
  std::vector<double> all(static_cast<std::size_t>(wide));
  symmetric_eigen(copy.data(), wide, all.data(), nullptr, threads);
  const double top = all.back();
  // Squaring loses the small half of the digits. Measure the directions it
  // cannot resolve on the rows themselves.
  i64 weak = 0;
  while (weak < wide && all[static_cast<std::size_t>(weak)] <= std::sqrt(kEps) * top) ++weak;
  Buffer<double> inner;  // r x wide, directions in the coordinates of `rows`
  i64 r = wide;
  if (!weak) {
    std::copy(all.begin(), all.end(), value);
  } else {
    copy.release();
    // 1. Prune exact zero-variance columns (gram diagonal == 0.0 identically).
    std::vector<i64> act;
    act.reserve(static_cast<std::size_t>(wide));
    for (i64 j = 0; j < wide; ++j) {
      if (gram[j * wide + j] > 0.0) act.push_back(j);
    }
    const i64 active = static_cast<i64>(act.size());
    if (!active) return 0;

    // Re-check active sub-Gram eigenvalues if any zero column was pruned.
    Buffer<double> gram_act, vec_act;
    std::vector<double> all_act(static_cast<std::size_t>(active));
    i64 weak_act = weak;
    double top_act = top;
    if (active < wide) {
      gram_act.reset(active * active);
      for (i64 i = 0; i < active; ++i) {
        const i64 ri = act[static_cast<std::size_t>(i)];
        for (i64 j = 0; j < active; ++j) gram_act[i * active + j] = gram[ri * wide + act[static_cast<std::size_t>(j)]];
      }
      Buffer<double> copy_act(active * active);
      std::copy_n(gram_act.data(), active * active, copy_act.data());
      symmetric_eigen(copy_act.data(), active, all_act.data(), nullptr, threads);
      top_act = all_act.back();
      weak_act = 0;
      while (weak_act < active && all_act[static_cast<std::size_t>(weak_act)] <= std::sqrt(kEps) * top_act) ++weak_act;
    } else {
      all_act = all;
      gram_act = std::move(gram);
    }
    gram.release();

    if (!weak_act) {
      // Every non-constant column is full rank: coordinate basis on active columns is exact.
      r = active;
      std::copy(all_act.begin(), all_act.end(), value);
      inner.reset(r * wide);
      std::fill_n(inner.data(), r * wide, 0.0);
      for (i64 i = 0; i < r; ++i) inner[i * wide + act[static_cast<std::size_t>(i)]] = 1.0;
    } else {
      // 2. Parallel blocked Householder QR directly on active centred rows (never squares R!).
      detail::Triangle triangle(active);
      const i64 batch = std::max<i64>(active, tile_rows(wide));
      Buffer<double> x(batch * wide), xa(active < wide ? batch * active : 1);
      for (i64 a = 0; a < m; a += batch) {
        const i64 have = std::min(batch, m - a);
        rows(a, a + have, x.data());
        if (active < wide) {
          parallel_for(have, 16, threads, [&](i64 lo, i64 hi, int) {
            for (i64 i = lo; i < hi; ++i) {
              const double* src = x.data() + i * wide;
              double* dst = xa.data() + i * active;
              for (i64 j = 0; j < active; ++j) dst[j] = src[act[static_cast<std::size_t>(j)]];
            }
          });
          triangle.add(xa.data(), have, threads);
        } else {
          triangle.add(x.data(), have, threads);
        }
      }
      x.release();
      xa.release();
      const double* R = triangle.data();

      auto solve_full_svd = [&]() -> bool {
        Buffer<double> u(active * active), v(active * active);
        std::vector<double> s(static_cast<std::size_t>(active));
        const i64 found = thin_svd(R, active, active, u.data(), s.data(), v.data(), threads);
        if (!found) { r = 0; return true; }
        const double least = kEps * static_cast<double>(std::min(n, d)) * s[0];
        r = 0;
        while (r < found && s[static_cast<std::size_t>(r)] > least) ++r;
        if (!r) return true;
        inner.reset(r * wide);
        std::fill_n(inner.data(), r * wide, 0.0);
        for (i64 i = 0; i < r; ++i) {
          const i64 src = r - 1 - i;
          value[i] = s[static_cast<std::size_t>(src)] * s[static_cast<std::size_t>(src)];
          const double* vs = v.data() + src * active;
          double* dst = inner.data() + i * wide;
          for (i64 j = 0; j < active; ++j) dst[act[static_cast<std::size_t>(j)]] = vs[j];
        }
        return true;
      };

      bool done = false;
      if (active > 256 && weak_act < active) {
        const double least = kEps * static_cast<double>(std::min(n, d)) * std::sqrt(top_act);
        detail::PeelResult res = detail::peel_triangle(R, active, least, threads);
        if (res.ok) {
          r = static_cast<i64>(res.vals.size());
          if (!r) return 0;
          std::sort(res.vals.begin(), res.vals.end());
          std::copy(res.vals.begin(), res.vals.end(), value);
          inner.reset(r * wide);
          std::fill_n(inner.data(), r * wide, 0.0);
          if (res.is_kept) {
            for (i64 i = 0; i < r; ++i) {
              const double* src = res.basis_rows.data() + i * active;
              double* dst = inner.data() + i * wide;
              for (i64 j = 0; j < active; ++j) dst[act[static_cast<std::size_t>(j)]] = src[j];
            }
          } else if (res.count == 0) {
            for (i64 i = 0; i < r; ++i) inner[i * wide + act[static_cast<std::size_t>(i)]] = 1.0;
          } else {
            // res.basis_rows holds n_null orthonormal null rows -> transpose and take orthogonal complement!
            Buffer<double> z_null(active * res.count);
            for (i64 i = 0; i < active; ++i) {
              for (i64 k = 0; k < res.count; ++k) z_null[i * res.count + k] = res.basis_rows[k * active + i];
            }
            Buffer<double> q2(r * active);
            detail::orthogonal_complement(z_null.data(), active, res.count, q2.data(), threads);
            for (i64 i = 0; i < r; ++i) {
              const double* src = q2.data() + i * active;
              double* dst = inner.data() + i * wide;
              for (i64 j = 0; j < active; ++j) dst[act[static_cast<std::size_t>(j)]] = src[j];
            }
          }
          done = true;
        }
      }
            if (!done) solve_full_svd();
      if (!r) return 0;
    }
  }
  if (r == d) return r;
  axes.reset(d * r);
  if (!basis.size()) {
    for (i64 i = 0; i < r; ++i) {
      for (i64 h = 0; h < d; ++h) axes[h * r + i] = inner[i * d + h];
    }
    return r;
  }
  Buffer<double> out;
  const double* from = basis.data();
  if (inner.size()) {
    out.reset(r * d);
    product(inner.data(), r, wide, basis.data(), d, out.data(), threads);
    from = out.data();
  }
  for (i64 i = 0; i < r; ++i) {
    for (i64 h = 0; h < d; ++h) axes[h * r + i] = from[i * d + h];
  }
  return r;
}

}  // namespace fissure
