// Blocks of rows: moments, a common metric, and the products of two blocks that
// a merge test needs. A block is a list of rows about their mean; it is read
// where the caller keeps it, or used through its d x d scatter matrix.
#pragma once
#include "rows.hpp"

namespace fissure {

// The rows of a source in canonical order (null: as they stand), optionally on
// the axes that carry all of their variation.
struct Measure {
  const Source* source;
  const u32* order;
  i64 n;
  const double* axes;  // d x r, or null
  i64 r;
  i64 dimension() const { return axes ? r : source->d; }
};

class Loader {
 public:
  Loader(const Measure& m, int threads) : m_(m) {
    if (m.axes) factor_ = std::make_unique<RightFactor>(m.axes, m.source->d, m.r, threads);
  }
  // Rows given by their canonical positions (null: from `first` on).
  void operator()(const u32* position, i64 first, i64 count, double* out) const {
    const i64 d = m_.source->d;
    auto row = [&](i64 t) {
      const i64 p = position ? static_cast<i64>(position[t]) : first + t;
      return m_.order ? static_cast<i64>(m_.order[p]) : p;
    };
    if (!factor_) {
      for (i64 t = 0; t < count; ++t) load_normalized(*m_.source, row(t), out + t * d);
      return;
    }
    std::vector<double> x(static_cast<std::size_t>(std::min<i64>(count, 64) * d));
    for (i64 a = 0; a < count; a += 64) {
      const i64 have = std::min<i64>(64, count - a);
      for (i64 t = 0; t < have; ++t) load_normalized(*m_.source, row(a + t), x.data() + t * d);
      factor_->multiply(x.data(), have, out + a * m_.r);
    }
  }
  // The same about a centre.
  void centred(const u32* position, i64 count, const double* center, double* out) const {
    const i64 d = m_.dimension();
    (*this)(position, 0, count, out);
    for (i64 t = 0; t < count; ++t) {
      for (i64 h = 0; h < d; ++h) out[t * d + h] -= center[h];
    }
  }

 private:
  Measure m_;
  std::unique_ptr<RightFactor> factor_;
};

// Canonical positions of the members of each block. `order` lists input rows,
// owner gives the site of an input row and label the block of a site.
struct Blocks {
  Buffer<i64> start;
  Buffer<u32> item;
  Blocks(const u32* order, i64 n, const u16* owner, const i32* label, i64 k) : start(k + 1), item(n) {
    for (i64 t = 0; t < n; ++t) ++start[label[owner[order[t]]] + 1];
    for (i64 b = 0; b < k; ++b) start[b + 1] += start[b];
    Buffer<i64> at(k);
    std::copy_n(start.data(), k, at.data());
    for (i64 t = 0; t < n; ++t) item[at[label[owner[order[t]]]]++] = static_cast<u32>(t);
  }
};

// Mean, trace of the scatter and third radial moment of every block, and the
// scatter matrix itself for the blocks that ask for one.
inline void block_moments(const Measure& m, const Blocks& blocks, i64 k, double* mean, double* radial, double* trace,
                          double* const* scatter, int threads) {
  const i64 d = m.dimension();
  const Loader load(m, threads);
  constexpr i64 kPiece = 1024;
  std::vector<i64> order(static_cast<std::size_t>(k));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return blocks.start[a + 1] - blocks.start[a] > blocks.start[b + 1] - blocks.start[b]; });
  Pool::instance().run(k, threads, [&](i64 q, int) {
    const i64 b = order[static_cast<std::size_t>(q)];
    const u32* item = blocks.item.data() + blocks.start[b];
    const i64 count = blocks.start[b + 1] - blocks.start[b];
    const i64 pieces = (count + kPiece - 1) / kPiece;
    const std::size_t width = static_cast<std::size_t>(d);
    std::vector<double> sums(static_cast<std::size_t>(pieces) * width, 0.0);
    parallel_for(count, kPiece, threads, [&](i64 lo, i64 hi, int) {
      std::vector<double> x(static_cast<std::size_t>(std::min<i64>(hi - lo, 64)) * width);
      double* s = sums.data() + (lo / kPiece) * d;
      for (i64 a = lo; a < hi; a += 64) {
        const i64 have = std::min<i64>(64, hi - a);
        load(item + a, 0, have, x.data());
        for (i64 t = 0; t < have; ++t) {
          for (i64 h = 0; h < d; ++h) s[h] += x[static_cast<std::size_t>(t * d + h)];
        }
      }
    });
    double* center = mean + b * d;
    std::fill(center, center + d, 0.0);
    for (i64 p = 0; p < pieces; ++p) {
      for (i64 h = 0; h < d; ++h) center[h] += sums[static_cast<std::size_t>(p * d + h)];
    }
    for (i64 h = 0; h < d; ++h) center[h] /= static_cast<double>(count);
    // sum (|x|^2 - mean |x|^2) x over centred rows, from three partial sums.
    std::vector<double> third(static_cast<std::size_t>(pieces) * width, 0.0), level(static_cast<std::size_t>(pieces), 0.0);
    std::fill(sums.begin(), sums.end(), 0.0);
    parallel_for(count, kPiece, threads, [&](i64 lo, i64 hi, int) {
      std::vector<double> x(static_cast<std::size_t>(std::min<i64>(hi - lo, 64)) * width);
      const i64 p = lo / kPiece;
      double *s = sums.data() + p * d, *c = third.data() + p * d;
      for (i64 a = lo; a < hi; a += 64) {
        const i64 have = std::min<i64>(64, hi - a);
        load.centred(item + a, have, center, x.data());
        for (i64 t = 0; t < have; ++t) {
          const double* row = x.data() + t * d;
          const double r2 = squared_norm(row, d);
          level[static_cast<std::size_t>(p)] += r2;
          for (i64 h = 0; h < d; ++h) {
            s[h] += row[h];
            c[h] += r2 * row[h];
          }
        }
      }
    });
    double total = 0.0;
    for (double v : level) total += v;
    trace[b] = total;
    const double typical = total / static_cast<double>(count);
    double* out = radial + b * d;
    std::fill(out, out + d, 0.0);
    for (i64 p = 0; p < pieces; ++p) {
      for (i64 h = 0; h < d; ++h) out[h] += third[static_cast<std::size_t>(p * d + h)] - typical * sums[static_cast<std::size_t>(p * d + h)];
    }
    if (scatter[b]) {
      std::fill(scatter[b], scatter[b] + d * d, 0.0);
      add_scatter(count, d, [&](i64 lo, i64 hi, double* x) { load.centred(item + lo, hi - lo, center, x); }, scatter[b], threads);
    }
  });
}

// Metric of the blocks: along each common axis of the pooled scatter W and of
// the centres C, the variance is one row's share of W plus that of the centres,
//   A = W / n + C' C / (k - 1).
// Rows are divided by the root of W first. There the centres span r directions
// v_i with singular values s_i, and the root of A^-1 is
//   sqrt(n) I + sum_i (1 / sqrt(1 / n + s_i^2 / (k - 1)) - sqrt(n)) v_i v_i'.
// Factoring A itself would square the ratio of the two scales.
class Metric {
 public:
  Metric(const double* pooled, i64 d, const double* centres, i64 k, double n, int threads) : d_(d), root_(std::sqrt(n)), factor_(pooled, d, threads) {
    if (!factor_.valid()) return;
    Buffer<double> z(k * d), u(k * std::min(k, d)), v(std::min(k, d) * d);
    std::copy_n(centres, k * d, z.data());
    factor_.solve(z.data(), k);
    std::vector<double> s(static_cast<std::size_t>(std::min(k, d)));
    r_ = thin_svd(z.data(), k, d, u.data(), s.data(), v.data(), threads);
    free_ = static_cast<double>(d - r_);
    for (i64 i = 0; i < r_; ++i) free_ += 1.0 / (1.0 + s[static_cast<std::size_t>(i)] * s[static_cast<std::size_t>(i)]);
    if (!r_) return;
    Buffer<double> upright(d * r_);
    for (i64 i = 0; i < r_; ++i) {
      const double own = s[static_cast<std::size_t>(i)] / std::sqrt(std::max(1.0, static_cast<double>(k - 1)));
      const double change = 1.0 / std::hypot(1.0 / root_, own) - root_;
      for (i64 h = 0; h < d; ++h) {
        upright[h * r_ + i] = v[i * d + h];
        v[i * d + h] *= change;
      }
    }
    along_ = std::make_unique<RightFactor>(upright.data(), d, r_);
    back_ = std::make_unique<RightFactor>(v.data(), r_, d);
  }
  bool valid() const { return factor_.valid(); }
  // Dimensions left to the spread once the centres have claimed theirs.
  double free_dimension() const { return free_; }

  void apply(double* x, i64 m, int threads) const {
    const i64 grain = std::max<i64>(kStrip, (i64{1} << 18) / (d_ * d_) / kStrip * kStrip);
    parallel_for(m, grain, threads, [&](i64 a, i64 b, int) { apply(x + a * d_, b - a); });
  }

  // Turn m rows into rows y with |y|^2 = x A^-1 x'.
  void apply(double* x, i64 m) const {
    factor_.solve(x, m);
    std::vector<double> t(static_cast<std::size_t>(m * r_)), y(static_cast<std::size_t>(r_ ? m * d_ : 0));
    if (r_) {
      along_->multiply(x, m, t.data());
      back_->multiply(t.data(), m, y.data());
    }
    for (i64 e = 0; e < m * d_; ++e) x[e] = root_ * x[e] + (r_ ? y[static_cast<std::size_t>(e)] : 0.0);
  }

 private:
  i64 d_, r_ = 0;
  double root_, free_ = 0.0;
  Factor factor_;
  std::unique_ptr<RightFactor> along_, back_;
};

// Sums of q = |x - mean_b|^2 in a metric and of q^2 over each block.
inline void whitened_moments(const Measure& m, const Blocks& blocks, i64 k, const double* mean, const Metric& metric,
                             double* second, double* fourth, int threads) {
  const i64 d = m.dimension();
  const Loader load(m, threads);
  constexpr i64 kPiece = 256;
  struct Piece {
    i64 block, lo, hi;
  };
  std::vector<Piece> pieces;
  for (i64 b = 0; b < k; ++b) {
    for (i64 t = blocks.start[b]; t < blocks.start[b + 1]; t += kPiece) pieces.push_back({b, t, std::min(blocks.start[b + 1], t + kPiece)});
  }
  std::vector<double> two(pieces.size()), four(pieces.size());
  Pool::instance().run(static_cast<i64>(pieces.size()), threads, [&](i64 q, int) {
    const Piece& e = pieces[static_cast<std::size_t>(q)];
    const i64 count = e.hi - e.lo;
    std::vector<double> x(static_cast<std::size_t>(count * d));
    load.centred(blocks.item.data() + e.lo, count, mean + e.block * d, x.data());
    metric.apply(x.data(), count);
    double a = 0.0, b = 0.0;
    for (i64 t = 0; t < count; ++t) {
      const double r2 = squared_norm(x.data() + t * d, d);
      a += r2;
      b += r2 * r2;
    }
    two[static_cast<std::size_t>(q)] = a;
    four[static_cast<std::size_t>(q)] = b;
  });
  std::fill(second, second + k, 0.0);
  std::fill(fourth, fourth + k, 0.0);
  for (std::size_t q = 0; q < pieces.size(); ++q) {
    second[pieces[q].block] += two[q];
    fourth[pieces[q].block] += four[q];
  }
}

struct Block {
  const u32* rows;      // canonical positions
  i64 count;
  const double* mean;
  const double* dense;  // scatter matrix, or null
};

// Scatter matrix of a block from its rows.
inline void block_scatter(const Loader& load, const Block& b, i64 d, double* out, int threads) {
  std::fill(out, out + d * d, 0.0);
  add_scatter(b.count, d, [&](i64 lo, i64 hi, double* x) { load.centred(b.rows + lo, hi - lo, b.mean, x); }, out, threads);
}

// Sum of the scatter matrices of all blocks.
inline void pooled_scatter(const Loader& load, const Block* block, i64 k, i64 d, double* out, int threads) {
  std::vector<i64> start{0};
  for (i64 b = 0; b < k; ++b) start.push_back(start.back() + block[b].count);
  std::fill(out, out + d * d, 0.0);
  add_scatter(start.back(), d, [&](i64 a, i64 b, double* x) {
    std::size_t q = static_cast<std::size_t>(std::upper_bound(start.begin(), start.end(), a) - start.begin()) - 1;
    for (i64 t = a; t < b; ++q) {
      const i64 end = std::min(b, start[q + 1]);
      load.centred(block[q].rows + (t - start[q]), end - t, block[q].mean, x + (t - a) * d);
      t = end;
    }
  }, out, threads);
}

// Log ratio of the observed concentration of q over a block to that of a
// Gaussian with the same scatter and, on request, the variance of the ratio.
//
// Conditional on scatter, a centred Gaussian block has Haar-distributed row
// directions in the f = m - 1 dimensions without its mean. Only the traceless
// part E of its spectrum there can fluctuate under these rotations, through
// tr E^2 and tr E^4; in one and two dimensions the fourth-power sum is constant.
inline void concentration(const Loader& load, const Block* block, i64 k, i64 d, const Metric& metric, const double* second,
                          const double* fourth, double* log_ratio, double* variance, int threads) {
  // A large block needs two matrices: as many at once as fit into a tile.
  const int team = static_cast<int>(std::max<i64>(1, std::min<i64>(threads, (i64{1} << 25) / (16 * d * d))));
  Pool::instance().run(k, team, [&](i64 b, int) {
    log_ratio[b] = 0.0;
    if (variance) variance[b] = 0.0;
    if (second[b] == 0.0) return;
    // The whitened scatter, or the Gram matrix of whitened rows, which has
    // the same non-zero spectrum.
    const Block& own = block[b];
    const bool wide = own.count < d;
    const i64 side = wide ? own.count : d;
    Buffer<double> g(side * side);
    {
      Buffer<double> x(side * d);
      if (wide) {
        load.centred(own.rows, side, own.mean, x.data());
        metric.apply(x.data(), side, threads);
        cross(x.data(), side, x.data(), side, d, g.data(), threads);
      } else {
        block_scatter(load, own, d, x.data(), threads);
        metric.apply(x.data(), d, threads);
        transpose(x.data(), d, d, g.data(), threads);
        metric.apply(g.data(), d, threads);
      }
    }
    for (double& v : g) v /= second[b];
    const double n = static_cast<double>(own.count), t2 = squared_norm(g.data(), side * side);
    const double expected = (1.0 + 2.0 * t2) * (n - 1.0) / (n + 1.0);
    log_ratio[b] = std::log(n * fourth[b] / (second[b] * second[b]) / expected);
    const double f = n - 1.0;
    if (!variance || f <= 2.0) return;
    // Take off the mean 1 / f on the f dimensions. Rows leave their common
    // mean out; a d x d scatter leaves f - d of the dimensions empty.
    for (i64 i = 0; i < side; ++i) {
      g[i * side + i] -= 1.0 / f;
      if (!wide) continue;
      for (i64 j = 0; j < side; ++j) g[i * side + j] += 1.0 / (f * n);
    }
    const double empty = wide ? 0.0 : f - static_cast<double>(d);
    // tr E^4 = |E E'|^2, one symmetric product.
    Buffer<double> square(side * side);
    add_scatter(side, side, [&](i64 lo, i64 hi, double* out) { std::copy(g.data() + lo * side, g.data() + hi * side, out); }, square.data(), threads);
    const double u = squared_norm(g.data(), side * side) + empty / (f * f);
    const double v = squared_norm(square.data(), side * side) + empty / (f * f * f * f);
    const double numerator = std::max(0.0, (f * f + 6.0 * f + 12.0) * u * u + 2.0 * f * (f + 2.0) * v);
    variance[b] = 8.0 * (f - 2.0) * numerator / ((f + 2.0) * (f + 2.0) * (f + 4.0) * (f + 6.0)) / (expected * expected);
  });
}

// out = v S for q vectors v (q x d).
inline void act(const Loader& load, const Block& b, const double* v, i64 q, i64 d, double* out, int threads) {
  if (b.dense) return product(v, q, d, b.dense, d, out, threads);
  constexpr i64 kPiece = 64;
  const i64 pieces = (b.count + kPiece - 1) / kPiece;
  Buffer<double> part(pieces * q * d);
  parallel_for(b.count, kPiece, threads_for(b.count * d * (q + 1), i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
    std::vector<double> z(static_cast<std::size_t>((hi - lo) * d));
    load.centred(b.rows + lo, hi - lo, b.mean, z.data());
    double* own = part.data() + lo / kPiece * q * d;
    for (i64 t = 0; t < hi - lo; ++t) {
      const double* row = z.data() + t * d;
      for (i64 e = 0; e < q; ++e) {
        const double along = dot(row, v + e * d, d);
        double* y = own + e * d;
        for (i64 h = 0; h < d; ++h) y[h] += along * row[h];
      }
    }
  });
  std::fill(out, out + q * d, 0.0);
  for (i64 p = 0; p < pieces; ++p) {
    for (i64 e = 0; e < q * d; ++e) out[e] += part[p * q * d + e];
  }
}

// Inner product of the scatter matrices of two blocks. Between rows it is the
// sum of all squared products of a row of one with a row of the other.
inline double inner(const Loader& load, const Block& a, const Block& b, i64 d, int threads) {
  if (a.dense && b.dense) {
    return parallel_sum(d * d, i64{1} << 15, threads, [&](i64 lo, i64 hi) { return dot(a.dense + lo, b.dense + lo, hi - lo); });
  }
  if (a.dense) return inner(load, b, a, d, threads);
  if (b.dense) {  // sum of z S z'
    const RightFactor right(b.dense, d, d);
    return parallel_sum(a.count, 64, threads_for(a.count * d * d, i64{1} << 18, threads), [&](i64 lo, i64 hi) {
      Buffer<double> z((hi - lo) * d), y((hi - lo) * d);
      load.centred(a.rows + lo, hi - lo, a.mean, z.data());
      right.multiply(z.data(), hi - lo, y.data());
      return dot(z.data(), y.data(), (hi - lo) * d);
    });
  }
  if (a.count < b.count) return inner(load, b, a, d, threads);
  // Of a table with itself only the part up to the diagonal is formed.
  const bool same = a.rows == b.rows;
  const RowFactor right(b.count, d, [&](i64 lo, i64 hi, double* x) { load.centred(b.rows + lo, hi - lo, b.mean, x); }, threads);
  return parallel_sum(a.count, 64, threads_for(a.count * b.count * d, i64{1} << 18, threads), [&](i64 lo, i64 hi) {
    Buffer<double> z((hi - lo) * d), y((hi - lo) * b.count);
    load.centred(a.rows + lo, hi - lo, a.mean, z.data());
    const i64 width = right.multiply(z.data(), hi - lo, y.data(), same ? hi : b.count);
    double sum = 0.0;
    for (i64 i = lo; i < hi; ++i) {
      const double* row = y.data() + (i - lo) * width;
      sum += same ? 2.0 * squared_norm(row, i) + row[i] * row[i] : squared_norm(row, width);
    }
    return sum;
  });
}

// v' S v for q vectors v (q x d), from the rows.
inline void forms(const Loader& load, const Block& b, const double* v, i64 q, i64 d, double* out, int threads) {
  constexpr i64 kPiece = 256;
  const RowFactor right(q, d, [&](i64 lo, i64 hi, double* x) { std::copy(v + lo * d, v + hi * d, x); }, threads);
  const i64 pieces = (b.count + kPiece - 1) / kPiece;
  Buffer<double> part(pieces * q);
  parallel_for(b.count, kPiece, threads_for(b.count * d * (q + 1), i64{1} << 16, threads), [&](i64 lo, i64 hi, int) {
    Buffer<double> z((hi - lo) * d), y((hi - lo) * q);
    load.centred(b.rows + lo, hi - lo, b.mean, z.data());
    right.multiply(z.data(), hi - lo, y.data(), q);
    double* own = part.data() + lo / kPiece * q;
    for (i64 t = 0; t < hi - lo; ++t) {
      for (i64 e = 0; e < q; ++e) own[e] += y[t * q + e] * y[t * q + e];
    }
  });
  std::fill(out, out + q, 0.0);
  for (i64 p = 0; p < pieces; ++p) {
    for (i64 e = 0; e < q; ++e) out[e] += part[p * q + e];
  }
}

// l += A S A' for r directions A, given as the right factor A' (d x r).
inline void add_projected(const Loader& load, const Block& b, const double* axes, const RightFactor& upright, i64 r, i64 d, double* l, int threads) {
  if (b.dense) {
    Buffer<double> y(r * d), s(r * r);
    product(axes, r, d, b.dense, d, y.data(), threads);
    parallel_for(r, kStrip, threads_for(r * r * d, i64{1} << 18, threads), [&](i64 lo, i64 hi, int) { upright.multiply(y.data() + lo * d, hi - lo, s.data() + lo * r); });
    for (i64 e = 0; e < r * r; ++e) l[e] += s[e];
    return;
  }
  add_scatter(b.count, r, [&](i64 lo, i64 hi, double* out) {
    std::vector<double> z(static_cast<std::size_t>((hi - lo) * d));
    load.centred(b.rows + lo, hi - lo, b.mean, z.data());
    upright.multiply(z.data(), hi - lo, out);
  }, l, threads, r * d / 4);
}

}  // namespace fissure
