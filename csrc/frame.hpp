// The leading directions of a set of rows and an order in which similar rows
// stand together. Both let a neighbour search give up on most pairs early. They
// change only its speed: every pair that could matter is measured in full.
#pragma once
#include "points.hpp"
#include "spectrum.hpp"

namespace fissure {

// Coordinates along q orthonormal directions, and the length of the rest.
struct Leads {
  i64 q = 0;
  Buffer<float> value;  // n x q
  Buffer<float> rest;   // n, rounded up
};

namespace detail {
inline float round_down(double v) {
  if (!(v > -kFloatMax)) return -kFloatMax;
  float f = static_cast<float>(v);
  return static_cast<double>(f) > v ? std::nextafter(f, -kFloatMax) : f;
}
inline float round_up(double v) { return -round_down(-v); }
}  // namespace detail

// The leading directions of a sample, by a few rounds of subspace iteration.
// They need not be exact, only orthonormal.
class Directions {
 public:
  Directions(const Source& p, i64 q, int threads) : d_(p.d) {
    const i64 sample = std::min<i64>(p.n, std::max<i64>(1024, 8 * q));
    Buffer<double> x(sample * d_), b(q * d_), c(sample * q), e, upright(q * d_), turned(q * sample);
    parallel_for(sample, 16, threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) load_normalized(p, i * p.n / sample, x.data() + i * d_);
    });
    for (i64 i = 0; i < q; ++i) std::copy_n(x.data() + (i * sample / q) * d_, d_, b.data() + i * d_);
    auto transpose = [](const double* a, i64 m, i64 n, double* out) {
      for (i64 i = 0; i < m; ++i) {
        for (i64 j = 0; j < n; ++j) out[j * m + i] = a[i * n + j];
      }
    };
    q_ = q;
    for (int round = 0;; ++round) {
      q_ = detail::row_space(b.data(), q_, d_, kEps * std::sqrt(squared_norm(b.data(), q_ * d_)), e, threads);
      if (!q_) return;
      transpose(e.data(), q_, d_, upright.data());
      if (round == 3) break;
      product(x.data(), sample, d_, upright.data(), q_, c.data(), threads);
      transpose(c.data(), sample, q_, turned.data());
      product(turned.data(), q_, sample, x.data(), d_, b.data(), threads);
    }
    down_ = std::make_unique<RightFactor>(upright.data(), d_, q_);
  }

  i64 count() const { return q_; }

  // Leading coordinates (m x q) and rest of m normalized rows; y holds m x q.
  void project(const double* x, i64 m, double* y, float* value, float* rest) const {
    down_->multiply(x, m, y);
    for (i64 i = 0; i < m; ++i) {
      const double all = squared_norm(x + i * d_, d_), lead = squared_norm(y + i * q_, q_);
      rest[i] = detail::round_up(std::sqrt(std::max(0.0, all - lead) + 1e-12 * all));
      for (i64 h = 0; h < q_; ++h) value[i * q_ + h] = static_cast<float>(y[i * q_ + h]);
    }
  }

  // f(first, count, value, rest) on consecutive runs of the rows of a source.
  template <class F>
  void each(const Source& p, int threads, F&& f) const {
    const i64 rows = std::max<i64>(16, 16384 / d_);
    parallel_for(p.n, rows, threads, [&](i64 lo, i64 hi, int) {
      const std::size_t m = static_cast<std::size_t>(hi - lo), q = static_cast<std::size_t>(q_);
      std::vector<double> x(m * static_cast<std::size_t>(d_)), y(m * q);
      std::vector<float> value(m * q), rest(m);
      for (i64 i = lo; i < hi; ++i) load_normalized(p, i, x.data() + (i - lo) * d_);
      project(x.data(), hi - lo, y.data(), value.data(), rest.data());
      f(lo, hi - lo, value.data(), rest.data());
    });
  }

  Leads all(const Source& p, int threads) const {
    Leads out;
    out.q = q_;
    out.value.reset(p.n * q_);
    out.rest.reset(p.n);
    each(p, threads, [&](i64 first, i64 count, const float* value, const float* rest) {
      std::copy_n(value, count * q_, out.value.data() + first * q_);
      std::copy_n(rest, count, out.rest.data() + first);
    });
    return out;
  }

 private:
  i64 d_, q_ = 0;
  std::unique_ptr<RightFactor> down_;
};

// An order of the rows in which every run of `leaf` rows, and every run of
// runs, is compact in the leading coordinates and the length of the rest: halve
// along the coordinate of largest variance. Inside a leaf the rows stand by
// length, for short rows are near to more of the others. Keeps the cuts, so
// that other rows can be sent to a leaf.
class Layout {
 public:
  Layout(const Leads& leads, i64 n, i64 leaf, int threads) : leaf_(leaf), q_(leads.q), leaves_((n + leaf - 1) / leaf), order(static_cast<std::size_t>(n)) {
    std::iota(order.begin(), order.end(), 0u);
    std::vector<Node> level{{0, leaves_, 0}}, next;
    while (!level.empty()) {
      next.clear();
      for (const Node& c : level) {
        if (c.end - c.begin < 2) continue;
        const i64 middle = half(c.begin, c.end);
        if (cut_.size() <= static_cast<std::size_t>(c.id)) cut_.resize(static_cast<std::size_t>(2 * c.id + 2));
        next.push_back({c.begin, middle, 2 * c.id + 1});
        next.push_back({middle, c.end, 2 * c.id + 2});
      }
      Pool::instance().run(static_cast<i64>(level.size()), threads, [&](i64 t, int) {
        const Node& c = level[static_cast<std::size_t>(t)];
        c.end - c.begin >= 2 ? split(leads, n, c) : line_up(leads, n, c.begin);
      });
      level.swap(next);
    }
  }

  // Leaf to which a row with these leading coordinates and rest belongs.
  u32 send(const float* y, float rest) const {
    i64 a = 0, b = leaves_, id = 0;
    while (b - a > 1) {
      const Cut& c = cut_[static_cast<std::size_t>(id)];
      const i64 middle = half(a, b);
      const bool left = (c.axis < q_ ? y[c.axis] : rest) < c.value;
      (left ? b : a) = middle;
      id = 2 * id + (left ? 1 : 2);
    }
    return static_cast<u32>(a);
  }

 private:
  struct Node {
    i64 begin, end, id;
  };
  struct Cut {
    i64 axis = 0;
    float value = 0.0f;
  };
  static i64 half(i64 a, i64 b) { return a + (b - a + 1) / 2; }

  void split(const Leads& leads, i64 n, const Node& c) {
    u32 *first = order.data() + c.begin * leaf_, *last = order.data() + std::min(n, c.end * leaf_);
    u32* middle = order.data() + half(c.begin, c.end) * leaf_;
    auto at = [&](u32 i, i64 h) { return h < q_ ? leads.value[static_cast<i64>(i) * q_ + h] : leads.rest[i]; };
    std::vector<double> sum(static_cast<std::size_t>(q_ + 1), 0.0), square(static_cast<std::size_t>(q_ + 1), 0.0);
    for (const u32* i = first; i != last; ++i) {
      for (i64 h = 0; h <= q_; ++h) {
        const double v = at(*i, h);
        sum[static_cast<std::size_t>(h)] += v;
        square[static_cast<std::size_t>(h)] += v * v;
      }
    }
    i64 axis = 0;
    double widest = -1.0;
    for (i64 h = 0; h <= q_; ++h) {
      const double spread = square[static_cast<std::size_t>(h)] - sum[static_cast<std::size_t>(h)] * sum[static_cast<std::size_t>(h)] / static_cast<double>(last - first);
      if (spread > widest) {
        widest = spread;
        axis = h;
      }
    }
    std::nth_element(first, middle, last, [&](u32 a, u32 b) { return at(a, axis) < at(b, axis) || (at(a, axis) == at(b, axis) && a < b); });
    cut_[static_cast<std::size_t>(c.id)] = {axis, at(*middle, axis)};
  }

  void line_up(const Leads& leads, i64 n, i64 leaf) {
    u32 *first = order.data() + leaf * leaf_, *last = order.data() + std::min(n, (leaf + 1) * leaf_);
    std::vector<std::pair<float, u32>> key;
    for (const u32* i = first; i != last; ++i) {
      const float* y = leads.value.data() + static_cast<i64>(*i) * q_;
      float all = leads.rest[*i] * leads.rest[*i];
      for (i64 h = 0; h < q_; ++h) all += y[h] * y[h];
      key.emplace_back(all, *i);
    }
    std::sort(key.begin(), key.end());
    for (std::size_t t = 0; t < key.size(); ++t) first[t] = key[t].second;
  }

  i64 leaf_, q_, leaves_;
  std::vector<Cut> cut_;

 public:
  std::vector<u32> order;  // row at every position
};

// Balls around runs of rows in the leading coordinates, the length of the rest
// being one more. That map never lengthens a distance, so two balls far apart
// hold no close pair. Radii include all rounding: with |x| the length of a row,
// its coordinates are off by less than kBlur |x|, and a computed distance of
// centres by a factor below 1 + kLoose.
class Balls {
 public:
  static constexpr double kBlur = 3e-6;
  static constexpr double kLoose = 4e-5;
  static constexpr i64 kMost = 128;  // leading coordinates: 4 (q + 8) half-units stay below kLoose
  static_assert(4.0 * (kMost + 8) / (1 << 24) < kLoose);

  Balls() = default;
  Balls(i64 count, i64 q)
      : count_(count), axes_(q + 1), centre_(count * axes_), packed_((count + kLanes - 1) / kLanes * kLanes * axes_), radius_(count), spread_((count + kLanes - 1) / kLanes * kLanes) {}

  i64 axes() const { return axes_; }
  const float* centre(i64 p) const { return centre_.data() + p * axes_; }
  float radius(i64 p) const { return radius_[p]; }

  // Ball p around m rows; row(t) gives q coordinates, rest(t) the last one.
  template <class Row, class Rest>
  void fit(i64 p, i64 m, Row&& row, Rest&& rest) {
    float* c = centre_.data() + p * axes_;
    const i64 q = axes_ - 1;
    std::array<double, kMost + 1> sum{};
    for (i64 t = 0; t < m; ++t) {
      const float* y = row(t);
      for (i64 h = 0; h < q; ++h) sum[static_cast<std::size_t>(h)] += y[h];
      sum[static_cast<std::size_t>(q)] += rest(t);
    }
    for (i64 h = 0; h < axes_; ++h) c[h] = static_cast<float>(sum[static_cast<std::size_t>(h)] / static_cast<double>(m));
    double far = 0.0, longest = 0.0, all = 0.0;
    for (i64 t = 0; t < m; ++t) {
      const float* y = row(t);
      const double last = rest(t), step = last - c[q];
      double d2 = step * step, length = last * last;
      for (i64 h = 0; h < q; ++h) {
        const double e = static_cast<double>(y[h]) - c[h];
        d2 += e * e;
        length += static_cast<double>(y[h]) * y[h];
      }
      far = std::max(far, d2);
      longest = std::max(longest, length);
      all += length;
    }
    double centre = 0.0;
    for (i64 h = 0; h < q; ++h) centre += static_cast<double>(c[h]) * c[h];
    spread_[p] = static_cast<float>(all / static_cast<double>(m) - centre);
    radius_[p] = detail::round_up((std::sqrt(far) + kBlur * std::sqrt(longest)) * (1.0 + kLoose) + kFloatMin);
    for (i64 h = 0; h < axes_; ++h) packed_[(p / kLanes * axes_ + h) * kLanes + p % kLanes] = c[h];
  }

  // For every ball of [p0, p1): a lower bound of its distance from a point, and
  // the mean squared distance of its rows, up to a constant, were the parts
  // beyond the leading coordinates at right angles. p0 is a multiple of kLanes
  // and both outputs have room up to the next one of p1.
  void gaps(const float* centre, i64 p0, i64 p1, float* least, float* mean) const {
    for (i64 p = p0; p < p1; p += kLanes) {
      vfloat acc = {};
      const float* c = packed_.data() + p * axes_;
      for (i64 h = 0; h + 1 < axes_; ++h) {
        const vfloat e = vset(centre[h]) - vload(c + h * kLanes);
        acc = vfma(e, e, acc);
      }
      vstore(mean + p - p0, acc + vload(spread_.data() + p));
      const vfloat e = vset(centre[axes_ - 1]) - vload(c + (axes_ - 1) * kLanes);
      alignas(64) float far[kLanes];
      vstore(far, vfma(e, e, acc));
      for (int l = 0; l < kLanes; ++l) least[p - p0 + l] = std::sqrt(far[l]) * static_cast<float>(1.0 - kLoose);
      for (i64 l = 0; l < std::min<i64>(kLanes, count_ - p); ++l) least[p - p0 + l] -= radius_[p + l];
    }
  }

 private:
  i64 count_ = 0, axes_ = 0;
  Buffer<float> centre_, packed_, radius_;
  Buffer<float> spread_;  // mean squared length of the rows less that of the centre
};

}  // namespace fissure
