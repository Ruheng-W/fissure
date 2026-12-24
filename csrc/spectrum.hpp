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
// An entry of e that is lost in the rounding of the whole matrix is zero:
// between two directions without any variation it would never fall below its
// neighbours on the diagonal.
template <class Rotate>
void implicit_ql(double* d, double* e, i64 m, Rotate&& rotate) {
  if (m) e[m - 1] = 0.0;
  double size = 0.0;
  for (i64 q = 0; q < m; ++q) size = std::max({size, std::fabs(d[q]), std::fabs(e[q])});
  for (i64 l = 0; l < m; ++l) {
    for (;;) {
      i64 q = l;
      for (; q + 1 < m; ++q) {
        if (std::fabs(e[q]) <= kEps * std::max(size, std::fabs(d[q]) + std::fabs(d[q + 1]))) break;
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

// Upper triangular R (d x d) with R'R = X'X for n rows X supplied by
// load(begin, end, out), found without squaring a number. A batch of rows is
// folded into R by reflections that move row j of R and the batch alone.
template <class Load>
void triangle(i64 n, i64 d, Load&& load, double* r, int threads) {
  constexpr i64 kPanel = 32;
  const i64 batch = std::min(n, tile_rows(d));
  Buffer<double> rows(batch * d), x(batch * d);  // x: the batch, column after column
  std::fill_n(r, d * d, 0.0);
  for (i64 i0 = 0; i0 < n; i0 += batch) {
    const i64 m = std::min(batch, n - i0);
    parallel_for(m, std::max<i64>(1, 65536 / d), threads, [&](i64 a, i64 b, int) { load(i0 + a, i0 + b, rows.data() + a * d); });
    transpose(rows.data(), m, d, x.data(), threads);
    for (i64 j0 = 0; j0 < d; j0 += kPanel) {
      const i64 p = std::min(kPanel, d - j0), after = j0 + p;
      double* v = x.data() + j0 * m;  // reflector c is one in row j0 + c of R, v[c] in the batch
      double t[kPanel][kPanel] = {};  // I - V T V' does all p of them at once
      for (i64 c = 0; c < p; ++c) {
        double *own = v + c * m, *top = r + (j0 + c) * d + j0;
        const double alpha = top[c], tail = squared_norm(own, m);
        if (!(tail > 0.0)) continue;
        const double beta = alpha > 0.0 ? -std::sqrt(alpha * alpha + tail) : std::sqrt(alpha * alpha + tail);
        for (i64 i = 0; i < m; ++i) own[i] /= alpha - beta;
        top[c] = beta;
        t[c][c] = (beta - alpha) / beta;
        for (i64 e = c + 1; e < p; ++e) {
          const double w = t[c][c] * (top[e] + dot(own, v + e * m, m));
          top[e] -= w;
          for (i64 i = 0; i < m; ++i) v[e * m + i] -= w * own[i];
        }
        double along[kPanel];
        for (i64 a = 0; a < c; ++a) along[a] = dot(v + a * m, own, m);
        for (i64 a = 0; a < c; ++a) {
          for (i64 b = a; b < c; ++b) t[a][c] -= t[c][c] * t[a][b] * along[b];
        }
      }
      parallel_for(d - after, 8, threads_for((d - after) * p * m, i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
        for (i64 j = after + lo; j < after + hi; ++j) {
          double seen[kPanel], *y = x.data() + j * m;
          for (i64 c = 0; c < p; ++c) seen[c] = r[(j0 + c) * d + j] + dot(v + c * m, y, m);
          for (i64 c = 0; c < p; ++c) {
            double w = 0.0;
            for (i64 a = 0; a <= c; ++a) w += t[a][c] * seen[a];
            r[(j0 + c) * d + j] -= w;
            for (i64 i = 0; i < m; ++i) y[i] -= w * v[c * m + i];
          }
        }
      });
    }
  }
}

// Orthonormal directions (r x d) that span m rows t (m x d), up to remainders
// which together are no longer than `least`. Reflections turn one row after
// another onto an axis, the longest remainder first. Overwrites t.
inline i64 row_space(double* t, i64 m, i64 d, double least, Buffer<double>& directions, int threads) {
  Buffer<double> reflector(std::min(m, d) * d);
  std::vector<double> half, rest(static_cast<std::size_t>(m));
  std::vector<i64> open(static_cast<std::size_t>(m));
  std::iota(open.begin(), open.end(), i64{0});
  for (i64 i = 0; i < m; ++i) rest[static_cast<std::size_t>(i)] = squared_norm(t + i * d, d);
  i64 r = 0;
  for (; r < std::min(m, d); ++r) {
    double all = 0.0;
    std::size_t pick = 0;
    for (std::size_t q = 0; q < open.size(); ++q) {
      const double own = rest[static_cast<std::size_t>(open[q])];
      all += own;
      if (own > rest[static_cast<std::size_t>(open[pick])]) pick = q;
    }
    if (!(all > least * least)) break;
    double* v = reflector.data() + r * d;
    std::copy_n(t + open[pick] * d + r, d - r, v + r);
    open.erase(open.begin() + static_cast<std::ptrdiff_t>(pick));
    const double alpha = v[r], tail = squared_norm(v + r + 1, d - r - 1), length = std::sqrt(alpha * alpha + tail);
    const double beta = alpha > 0.0 ? -length : length;
    v[r] = alpha - beta;
    half.push_back(beta * (beta - alpha));  // |v|^2 / 2
    const i64 left = static_cast<i64>(open.size());
    parallel_for(left, 8, threads_for(left * (d - r), i64{1} << 15, threads), [&](i64 lo, i64 hi, int) {
      for (i64 q = lo; q < hi; ++q) {
        const i64 i = open[static_cast<std::size_t>(q)];
        double* row = t + i * d;
        const double along = dot(row + r, v + r, d - r) / half.back();
        for (i64 h = r; h < d; ++h) row[h] -= along * v[h];
        rest[static_cast<std::size_t>(i)] = squared_norm(row + r + 1, d - r - 1);
      }
    });
  }
  directions.reset(std::max<i64>(1, r * d));
  parallel_for(r, 1, threads_for(r * r * d, i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
    for (i64 i = lo; i < hi; ++i) {
      double* e = directions.data() + i * d;
      e[i] = 1.0;
      for (i64 k = i + 1; k-- > 0;) {
        const double* v = reflector.data() + k * d;
        const double along = dot(e + k, v + k, d - k) / half[static_cast<std::size_t>(k)];
        for (i64 h = k; h < d; ++h) e[h] -= along * v[h];
      }
    }
  });
  return r;
}

}  // namespace detail

// Squared singular values, ascending, of n centred rows supplied by
// load(begin, end, out), without their null directions. Returns their number r.
// When r < d, `axes` receives r orthonormal directions as columns (d x r).
template <class Load>
i64 span(i64 n, i64 d, Load&& load, double* value, Buffer<double>& axes, int threads) {
  const bool tall = n > d;
  const i64 m = tall ? d : n - 1;
  if (m <= 0) return 0;
  Buffer<double> t, gram(m * m);
  if (tall) {
    add_scatter(n, d, load, gram.data(), threads);
  } else {
    // Reflect the constant onto the first row, where centred rows leave nothing.
    Buffer<double> x(n * d);
    load(0, n, x.data());
    const double scale = std::sqrt(static_cast<double>(n)), pivot = 1.0 + scale, half = scale * pivot;
    std::vector<double> g(x.data(), x.data() + d);
    for (double& v : g) v *= pivot;
    for (i64 i = 1; i < n; ++i) {
      for (i64 h = 0; h < d; ++h) g[static_cast<std::size_t>(h)] += x[i * d + h];
    }
    t.reset(m * d);
    for (i64 i = 0; i < m; ++i) {
      for (i64 h = 0; h < d; ++h) t[i * d + h] = x[(i + 1) * d + h] - g[static_cast<std::size_t>(h)] / half;
    }
    cross(t.data(), m, t.data(), m, d, gram.data(), threads);
  }
  std::vector<double> all(static_cast<std::size_t>(m));
  symmetric_eigen(gram.data(), m, all.data(), nullptr, threads);
  gram.release();
  const double top = all.back(), least = kEps * static_cast<double>(std::min(n, d)) * std::sqrt(std::max(0.0, top));
  if (!(top > 0.0)) return 0;
  const i64 plain = std::count_if(all.begin(), all.end(), [&](double v) { return v > std::sqrt(kEps) * top; });
  i64 r = m;
  if (!tall || plain < m) {
    // Squaring loses the small half of the digits: count the directions it
    // cannot resolve on the rows themselves, or on a triangle made of them.
    if (tall) {
      t.reset(d * d);
      detail::triangle(n, d, load, t.data(), threads);
    }
    Buffer<double> directions;
    r = detail::row_space(t.data(), m, d, least, directions, threads);
    axes.reset(r < d ? d * r : 0);
    if (r < d) transpose(directions.data(), r, d, axes.data(), threads);
  }
  for (i64 i = 0; i < r; ++i) value[i] = std::max(all[static_cast<std::size_t>(m - r + i)], least * least);
  return r;
}

}  // namespace fissure
