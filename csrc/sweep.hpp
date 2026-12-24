// Spectral sweeps: the softest direction of one group, scanned for the best
// prefix, and the two rules that decide whether that prefix pays.
#pragma once
#include "moving.hpp"
#include "spectrum.hpp"

namespace fissure {

// ----------------------------------------------------------- split rules
enum class Rule { kModularity, kInformation };

// One group at a time: its softest mode, the order it implies, and the best
// prefix of that order. All in one session of one team; sums run over fixed
// blocks of rows and are added in order, so the team never shows in a result.
class Sweep {
 public:
  // Returns the length of the best prefix of `order`, zero when none pays.
  i64 run(const Csr& a, const double* degree, double total, Rule rule, int threads, std::vector<i32>& order) {
    a_ = a;
    n_ = a.n;
    blocks_ = (n_ + kRows - 1) / kRows;
    basis_ = static_cast<int>(std::min<i64>(n_, kBasis));
    load_.assign(1, 0);
    for (i64 b = 0; b < blocks_; ++b) load_.push_back(load_.back() + a.ptr[std::min(n_, (b + 1) * kRows)] - a.ptr[b * kRows]);
    const std::size_t n = static_cast<std::size_t>(n_);
    if (root_.size() < n) {
      for (auto* x : {&local_, &diag_, &root_, &inverse_, &bend_, &mode_}) x->resize(n);
      order_.resize(n);
      other_.resize(n);
    }
    if (static_cast<i64>(vectors_.size()) < (basis_ + 1) * n_) vectors_.reset((basis_ + 1) * n_);
    sums_[0].resize(static_cast<std::size_t>(blocks_));
    sums_[1].resize(static_cast<std::size_t>(blocks_));
    order.resize(n);
    i64 end = 0;
    Pool::instance().team(threads, [&](int rank, int size, Barrier& barrier) {
      const auto [begin, stop] = share(load_, rank, size);
      Member me{rank, begin, stop, barrier};
      double volume = 0.0, norm = 0.0;
      if (!prepare(me, degree, total, rule, volume, norm)) return;
      iterate(me, norm);
      const i64 best = split(me, degree, total, rule, volume, order.data());
      if (!rank) end = best;
    });
    return end;
  }

 private:
  static constexpr i64 kRows = 256;
  static constexpr int kBasis = 20;  // vectors kept before a restart
  struct Member {
    int rank;
    i64 begin, end;
    Barrier& barrier;
  };
  using Sums = std::array<double, kBasis + 2>;

  // Successive phases write alternate sets of partial sums, so that one can be
  // read while the next is written.
  template <class F>
  void each(const Member& me, int set, F&& f) {
    for (i64 b = me.begin; b < me.end; ++b) f(b * kRows, std::min(n_, (b + 1) * kRows), sums_[set][static_cast<std::size_t>(b)]);
    me.barrier.wait();
  }
  double total(int set, int c) const {
    double t = 0.0;
    for (const Sums& s : sums_[set]) t += s[static_cast<std::size_t>(c)];
    return t;
  }
  double* row(int j) { return vectors_.data() + static_cast<i64>(j) * n_; }

  // The operator I - D^-1/2 W D^-1/2 restricted to the group, with its constant
  // mode lifted and, for the information rule, the label information of a step
  // that stays inside taken off. The first vector is the two-step return
  // probability, which every relabelling of the vertices leaves unchanged; a
  // constant one has no direction to follow.
  bool prepare(const Member& me, const double* degree, double all, Rule rule, double& volume, double& norm) {
    each(me, 0, [&](i64 lo, i64 hi, Sums& s) {
      s[0] = s[1] = 0.0;
      for (i64 i = lo; i < hi; ++i) {
        double inside = 0.0;
        for (i64 p = a_.ptr[i]; p < a_.ptr[i + 1]; ++p) inside += a_.w[p];
        local_[i] = inside;
        s[0] += degree[i];
        s[1] += inside;
      }
    });
    volume = total(0, 0);
    const double kept = total(0, 1), r = kept / volume, variance = r * (1.0 - r);
    double bend = 0.0;
    if (rule == Rule::kInformation && variance > 0.0) {
      // For the search only, relax binary entropy to its supremum log 2.
      const double address = 1.0 + std::log(all / volume);
      bend = std::sqrt((1.0 - r * std::log(2.0)) / (address * variance));
    }
    double* start = row(0);
    each(me, 1, [&](i64 lo, i64 hi, Sums& s) {
      for (i64 i = lo; i < hi; ++i) {
        diag_[i] = local_[i] / degree[i];
        root_[i] = std::sqrt(degree[i] / volume);
        inverse_[i] = 1.0 / std::sqrt(degree[i]);
        bend_[i] = root_[i] * (diag_[i] - r) * bend;
        double back = 0.0;
        for (i64 p = a_.ptr[i]; p < a_.ptr[i + 1]; ++p) back += a_.w[p] * a_.w[p] * (1.0 / degree[a_.col[p]]);
        start[i] = root_[i] * (back * (1.0 / degree[i]));
      }
      s[0] = squared_norm(start + lo, hi - lo);
      s[1] = dot(root_.data() + lo, start + lo, hi - lo);
    });
    const double raw = std::sqrt(total(1, 0)), along = total(1, 1);
    each(me, 0, [&](i64 lo, i64 hi, Sums& s) {
      for (i64 i = lo; i < hi; ++i) start[i] -= root_[i] * along;
      s[0] = squared_norm(start + lo, hi - lo);
    });
    norm = std::sqrt(total(0, 0));
    return raw != 0.0 && norm > std::sqrt(kEps) * raw;
  }

  // Thick-restart Lanczos with full reorthogonalisation for the lowest pair.
  // The small projected problem is solved by every member for itself.
  void iterate(const Member& me, double norm) {
    const int m = basis_, keep = std::max(1, m / 2);
    const double tolerance = std::sqrt(kEps);
    std::vector<double> h(static_cast<std::size_t>(m * m), 0.0), small, value, vectors;
    double *wide = mode_.data(), scale = 1.0 / norm;
    int have = 0;
    auto dots = [&](const double* w, i64 lo, i64 hi, int count, Sums& s) {
      for (int q = 0; q < count; ++q) s[static_cast<std::size_t>(q)] = dot(row(q) + lo, w + lo, hi - lo);
      s[static_cast<std::size_t>(count)] = squared_norm(w + lo, hi - lo);
    };
    auto remove = [&](double* w, i64 lo, i64 hi, int count, const Sums& c) {
      for (int q = 0; q < count; ++q) {
        const double f = c[static_cast<std::size_t>(q)];
        const double* v = row(q);
        for (i64 i = lo; i < hi; ++i) w[i] -= f * v[i];
      }
    };
    auto totals = [&](int set, int count) {
      Sums t{};
      for (const Sums& s : sums_[set]) {
        for (int c = 0; c < count; ++c) t[static_cast<std::size_t>(c)] += s[static_cast<std::size_t>(c)];
      }
      return t;
    };
    for (;;) {
      bool exhausted = false;
      int size = m;
      double beta = 0.0;
      for (int j = have; j < m; ++j) {
        double *v = row(j), *w = row(j + 1);
        each(me, 0, [&](i64 lo, i64 hi, Sums&) {
          for (i64 i = lo; i < hi; ++i) {
            v[i] *= scale;
            wide[i] = inverse_[i] * v[i];
          }
        });
        each(me, 0, [&](i64 lo, i64 hi, Sums& s) {
          for (i64 i = lo; i < hi; ++i) {
            const i64 p = a_.ptr[i];
            w[i] = diag_[i] * v[i] - inverse_[i] * gather_dot(a_.w + p, a_.col + p, wide, a_.ptr[i + 1] - p);
          }
          s[0] = dot(root_.data() + lo, v + lo, hi - lo);
          s[1] = dot(bend_.data() + lo, v + lo, hi - lo);
        });
        const double along = 2.0 * total(0, 0), off = total(0, 1);
        each(me, 1, [&](i64 lo, i64 hi, Sums& s) {
          for (i64 i = lo; i < hi; ++i) w[i] += root_[i] * along - bend_[i] * off;
          dots(w, lo, hi, j + 1, s);
        });
        const Sums first = totals(1, j + 2);
        each(me, 0, [&](i64 lo, i64 hi, Sums& s) {
          remove(w, lo, hi, j + 1, first);
          dots(w, lo, hi, j + 1, s);
        });
        const Sums second = totals(0, j + 2);
        each(me, 1, [&](i64 lo, i64 hi, Sums& s) {
          remove(w, lo, hi, j + 1, second);
          s[0] = squared_norm(w + lo, hi - lo);
        });
        beta = std::sqrt(total(1, 0));
        for (int q = 0; q <= j; ++q) {
          const std::size_t c = static_cast<std::size_t>(q);
          h[static_cast<std::size_t>(q * m + j)] = h[static_cast<std::size_t>(j * m + q)] = first[c] + second[c];
        }
        // A remainder that still shrinks at the second correction is rounding
        // noise: the reachable subspace is complete and its projection exact.
        if (!(beta > 0.717 * std::sqrt(second[static_cast<std::size_t>(j + 1)])) || j + 1 >= n_) {
          exhausted = true;
          size = j + 1;
          break;
        }
        scale = 1.0 / beta;
        if (j + 1 < m) h[static_cast<std::size_t>((j + 1) * m + j)] = h[static_cast<std::size_t>(j * m + j + 1)] = beta;
      }
      small.resize(static_cast<std::size_t>(size * size));
      for (int i = 0; i < size; ++i) std::copy_n(h.data() + i * m, size, small.data() + i * size);
      value.resize(static_cast<std::size_t>(size));
      vectors.resize(static_cast<std::size_t>(size * size));
      symmetric_eigen(small.data(), size, value.data(), vectors.data(), 1);
      const double residual = exhausted ? 0.0 : std::fabs(beta * vectors[static_cast<std::size_t>(size - 1)]);
      const bool done = exhausted || residual <= tolerance * std::max(std::pow(kEps, 2.0 / 3.0), std::fabs(value[0]));
      const int kept = done ? 1 : keep;
      each(me, 0, [&](i64 lo, i64 hi, Sums&) {
        double mixed[kBasis / 2 + 1][kRows];
        for (int k = 0; k < kept; ++k) {
          std::fill(mixed[k], mixed[k] + (hi - lo), 0.0);
          for (int j = 0; j < size; ++j) {
            const double c = vectors[static_cast<std::size_t>(k * size + j)];
            const double* v = row(j) + lo;
            for (i64 i = 0; i < hi - lo; ++i) mixed[k][i] += c * v[i];
          }
        }
        if (done) {
          for (i64 i = lo; i < hi; ++i) mode_[i] = mixed[0][i - lo] * inverse_[i];
          return;
        }
        for (int k = 0; k < kept; ++k) std::copy_n(mixed[k], hi - lo, row(k) + lo);
        std::copy_n(row(m) + lo, hi - lo, row(kept) + lo);
      });
      if (done) return;
      std::fill(h.begin(), h.end(), 0.0);
      for (int k = 0; k < kept; ++k) {
        h[static_cast<std::size_t>(k * m + k)] = value[static_cast<std::size_t>(k)];
        h[static_cast<std::size_t>(k * m + kept)] = h[static_cast<std::size_t>(kept * m + k)] = beta * vectors[static_cast<std::size_t>(k * size + size - 1)];
      }
      have = kept;
    }
  }

  // Scan all prefixes. The change of the cut at each vertex depends only on
  // the ranks of its neighbours.
  i64 split(const Member& me, const double* degree, double all, Rule rule, double volume, i32* order) {
    if (!me.rank) {
      std::pair<u64, i32>*from = order_.data(), *to = other_.data();
      sort_values(mode_.data(), n_, from, to);
      if (from != order_.data()) order_.swap(other_);
    }
    me.barrier.wait();
    double *rank = bend_.data(), *change = diag_.data();
    each(me, 0, [&](i64 lo, i64 hi, Sums&) {
      for (i64 t = lo; t < hi; ++t) {
        order[t] = order_[static_cast<std::size_t>(t)].second;
        rank[order[t]] = static_cast<double>(t);
      }
    });
    each(me, 0, [&](i64 lo, i64 hi, Sums&) {
      for (i64 i = lo; i < hi; ++i) {
        double after = 0.0, before = 0.0;
        for (i64 p = a_.ptr[i]; p < a_.ptr[i + 1]; ++p) {
          const i64 j = a_.col[p];
          if (rank[j] > rank[i]) after += a_.w[p];
          if (rank[j] < rank[i]) before += a_.w[p];
        }
        change[i] = after - before;
      }
    });
    if (me.rank) return 0;
    return rule == Rule::kInformation ? by_information(degree, all, volume, order) : by_modularity(degree, all, volume, order);
  }

  // One-step stability against the global volume.
  i64 by_modularity(const double* degree, double all, double volume, const i32* order) const {
    double left = 0.0, right = volume, cut = 0.0, best = 0.0;
    i64 end = 0;
    for (i64 t = 0; t + 1 < n_; ++t) {
      const i32 i = order[t];
      left += degree[i];
      right -= degree[i];
      cut += diag_[i];
      const double gain = left * right - all * cut;
      if (gain > best) {
        best = gain;
        end = t + 1;
      }
    }
    return end;
  }

  // Conditional information per visit: p, q are the children's shares of the
  // parent volume. Part of the label variance p q is predicted by whether a
  // step stays inside; the rest earns the address it reveals on a retained
  // step, and each crossing forfeits the parent's address.
  i64 by_information(const double* degree, double all, double volume, const i32* order) const {
    double kept = 0.0;
    for (i64 i = 0; i < n_; ++i) kept += local_[i];
    const double retained = kept / volume, variability = retained * (1.0 - retained), address = 1.0 + std::log(all / volume);
    double left = 0.0, right = volume, cut = 0.0, difference = 0.0, best = 0.0;
    i64 end = 0;
    for (i64 t = 0; t + 1 < n_; ++t) {
      const i32 i = order[t];
      left += degree[i];
      right -= degree[i];
      difference += local_[i] - retained * degree[i];
      cut += diag_[i];
      if (right <= 0.0) continue;  // below floating-point resolution
      const double p = left / volume, q = right / volume;
      const double info = -p * std::log(p) - q * std::log(q);
      const double slope = difference / volume;
      const double predicted = variability > 0.0 ? slope * slope / variability : 0.0;
      const double gain = predicted + (p * q - predicted) * (retained * info) - address * cut / volume;
      if (gain > best) {
        best = gain;
        end = t + 1;
      }
    }
    return end;
  }

  Csr a_;
  i64 n_ = 0, blocks_ = 0;
  int basis_ = 0;
  std::vector<i64> load_;
  std::vector<Sums> sums_[2];
  std::vector<double> local_, diag_, root_, inverse_, bend_, mode_;
  std::vector<std::pair<u64, i32>> order_, other_;
  Buffer<double> vectors_;
};

}  // namespace fissure
