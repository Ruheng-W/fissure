// Exact local moving on integer-valued meshes, its multilevel cycle, and the
// contraction that feeds it.
//
// Weights are positive integers below 2^53: every contact and volume is exact,
// the order of additions is free, and a zero sum means that nothing was added.
// Three exact shortcuts replace serial work:
//   * a pass confined to parents splits into independent problems;
//   * a parent seen before returns the pieces it returned before;
//   * a first visit to every vertex can be judged in parallel, because a
//     positive margin proves that the later serial visit changes nothing.
#pragma once
#include "base.hpp"

namespace fissure {

struct Csr {
  i64 n = 0;
  const i64* ptr = nullptr;
  const u16* col = nullptr;
  const double* w = nullptr;
};

struct OwnedCsr {
  i64 n = 0;
  Buffer<i64> ptr;
  Buffer<u16> col;
  Buffer<double> w;
  Csr view() const { return Csr{n, ptr.data(), col.data(), w.data()}; }
};

using Labels = std::vector<i32>;

inline i32 label_count(const Labels& z) {
  i32 k = 0;
  for (i32 v : z) k = std::max(k, v + 1);
  return k;
}

// Members of each label in ascending order.
struct Members {
  std::vector<i64> start;
  std::vector<i32> item;
  Members(const i32* z, i64 n, i32 k) : start(static_cast<std::size_t>(k) + 1, 0), item(static_cast<std::size_t>(n)) {
    for (i64 i = 0; i < n; ++i) ++start[static_cast<std::size_t>(z[i]) + 1];
    for (i32 c = 0; c < k; ++c) start[static_cast<std::size_t>(c) + 1] += start[static_cast<std::size_t>(c)];
    std::vector<i64> at(start.begin(), start.end() - 1);
    for (i64 i = 0; i < n; ++i) item[static_cast<std::size_t>(at[static_cast<std::size_t>(z[i])]++)] = static_cast<i32>(i);
  }
  i32 count() const { return static_cast<i32>(start.size()) - 1; }
  i64 size(i32 c) const { return start[static_cast<std::size_t>(c) + 1] - start[static_cast<std::size_t>(c)]; }
  const i32* begin(i32 c) const { return item.data() + start[static_cast<std::size_t>(c)]; }
};

// Groups from largest to smallest, so that long tasks start first.
inline std::vector<i32> by_size(const Members& m) {
  std::vector<i32> o(static_cast<std::size_t>(m.count()));
  std::iota(o.begin(), o.end(), 0);
  std::stable_sort(o.begin(), o.end(), [&](i32 a, i32 b) { return m.size(a) > m.size(b); });
  return o;
}

// Turn a forest in which every site points to a smaller one, or to itself,
// into labels numbered by smallest member. Parents are done before children.
inline void number(Labels& up) {
  i32 next = 0;
  for (std::size_t i = 0; i < up.size(); ++i) up[i] = up[i] == static_cast<i32>(i) ? next++ : up[static_cast<std::size_t>(up[i])];
}

// Connected pieces of every label, numbered by smallest member. Most contacts
// say nothing new: join every site to its first few neighbours of equal label;
// then only sites outside the largest piece of their label need a full scan,
// since a contact inside that piece is redundant. Roots hang below smaller
// ones only, so the outcome does not depend on the order of the threads.
inline Labels components(const Csr& g, const Labels& z, int threads) {
  constexpr int kFirst = 2;
  const i64 n = g.n;
  if (n <= 4096) threads = 1;
  Labels root(static_cast<std::size_t>(n));
  std::iota(root.begin(), root.end(), 0);
  i32* up = root.data();
  auto parent = [up](i32 i) { return __atomic_load_n(up + i, __ATOMIC_RELAXED); };
  auto find = [&](i32 i) {
    for (i32 p = parent(i); p != i; p = parent(i)) {
      const i32 q = parent(p);
      if (q != p) __atomic_store_n(up + i, q, __ATOMIC_RELAXED);
      i = p;
    }
    return i;
  };
  auto unite = [&](i32 a, i32 b) {
    for (;;) {
      a = find(a);
      b = find(b);
      if (a == b) return;
      if (a < b) std::swap(a, b);
      i32 expected = a;
      if (__atomic_compare_exchange_n(up + a, &expected, b, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return;
    }
  };
  auto scan = [&](i64 i, int most) {
    for (i64 p = g.ptr[i]; p < g.ptr[i + 1] && most; ++p) {
      const i32 j = g.col[p];
      if (j == i || z[static_cast<std::size_t>(j)] != z[static_cast<std::size_t>(i)]) continue;
      unite(static_cast<i32>(i), j);
      --most;
    }
  };
  parallel_for(n, 1024, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) scan(i, kFirst);
  });
  std::vector<i32> size(static_cast<std::size_t>(n), 0), largest(static_cast<std::size_t>(label_count(z)), -1);
  for (i64 i = 0; i < n; ++i) ++size[static_cast<std::size_t>(up[i] = up[up[i]] == up[i] ? up[i] : find(up[i]))];
  for (i64 i = 0; i < n; ++i) {
    i32& best = largest[static_cast<std::size_t>(z[static_cast<std::size_t>(i)])];
    if (best < 0 || size[static_cast<std::size_t>(i)] > size[static_cast<std::size_t>(best)]) best = static_cast<i32>(i);
  }
  parallel_for(n, 1024, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) {
      if (parent(static_cast<i32>(i)) != largest[static_cast<std::size_t>(z[static_cast<std::size_t>(i)])]) scan(i, std::numeric_limits<int>::max());
    }
  });
  number(root);
  return root;
}

inline void row_sums(const Csr& g, double* degree, int threads) {
  parallel_for(g.n, 2048, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) {
      double s = 0.0;
      for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) s += g.w[p];
      degree[i] = s;
    }
  });
}

inline std::vector<i32> ascending(const double* value, i64 n) {
  std::vector<i32> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](i32 a, i32 b) { return value[a] < value[b]; });
  return order;
}

// ------------------------------------------------------------ one problem
class Mover {
 public:
  // Positive-gain coordinate ascent from labels z (each < n) to a fixed point.
  // Returns the number of moves. Sites are visited from a queue. `settled`
  // announces labels near a fixed point: a parallel first look then proves
  // most visits idle in advance.
  i64 run(const Csr& g, const double* degree, double total, const i32* order, i32* z, bool settled, int threads) {
    g_ = g;
    degree_ = degree;
    total_ = total;
    n_ = g.n;
    grow();
    std::fill_n(vol_.data(), kLanes, kInf);
    std::fill_n(vol_.data() + kLanes, n_, 0.0);
    std::fill_n(size_.data(), n_, 0);
    std::fill_n(margin_.data(), n_, 0.0);
    std::fill_n(changed_.data(), n_, 0.0);
    std::fill_n(at_.data(), n_, 0.0);
    i64 labels = 0, longest = 0;
    for (i64 i = 0; i < n_; ++i) {
      label_[i] = static_cast<u16>(z[i]);
      vol(z[i]) += degree[i];
      ++size_[z[i]];
      labels = std::max<i64>(labels, z[i] + 1);
      longest = std::max(longest, g.ptr[i + 1] - g.ptr[i]);
    }
    vacant_ = 0;
    for (i64 c = n_ - 1; c >= 0; --c) {
      if (!size_[c]) free_[vacant_++] = static_cast<u16>(c);
    }
    moved_ = 0.0;
    if (settled) judge(labels, longest, threads);
    own_.fit(n_, longest);
    const i64 moves = sweep(order);
    for (i64 i = 0; i < n_; ++i) z[i] = label_[i];
    return moves;
  }

 private:
  static constexpr i64 kLanes = 4;
  static constexpr i64 kSoon = 3, kLater = 8;  // visits ahead

  // Contacts of one site by group. The slot of a group follows the lanes.
  struct Tally {
    std::vector<double> score;  // per slot; zero between visits
    std::vector<double> value;  // per contact
    std::vector<i32> slot;      // per contact
    void fit(i64 groups, i64 contacts) {
      if (static_cast<i64>(score.size()) < groups + kLanes) score.resize(static_cast<std::size_t>(groups + kLanes), 0.0);
      if (static_cast<i64>(slot.size()) >= contacts) return;
      value.resize(static_cast<std::size_t>(contacts));
      slot.resize(static_cast<std::size_t>(contacts));
    }
  };
  struct Choice {
    bool move;
    i32 dest;  // -1 asks for an empty group
    double margin;
  };

  static double up(double v) { return v * (1.0 + 2.0 * kEps) + kTiny; }

  // Gain of joining C after removing i: W(i, C) * total - degree(i) * vol(C).
  // The first best group in adjacency order wins; an exact tie never moves.
  // Contacts with the own group go to separate lanes, whose volume is infinite:
  // no value of theirs can win, and their additions need not wait in line.
  // Here and in move() no store address depends on a sum: a processor that
  // cannot tell where the last store went must hold back the next load.
  Choice visit(i32 i, Tally& t) const {
    const i64 begin = g_.ptr[i], degree = g_.ptr[i + 1] - begin;
    const u16* col = g_.col + begin;
    const double* w = g_.w + begin;
    const i32 old = label_[i];
    double *score = t.score.data(), *value = t.value.data();
    i32* slot = t.slot.data();
    double self = 0.0;
    for (i64 p = 0; p < degree; ++p) {
      const i32 j = col[p], h = label_[j];
      const i32 c = h == old ? static_cast<i32>(p % kLanes) : h + static_cast<i32>(kLanes);
      slot[p] = c;
      score[c] += w[p];
      self = j == i ? w[p] : self;
    }
    const double di = degree_[i];
    for (i64 p = 0; p < degree; ++p) value[p] = score[slot[p]] * total_ - di * vol_[slot[p]];
    const double top = maximum(value, degree);
    const double own = score[0] + score[1] + score[2] + score[3] - self;
    const double rest = vol(old) - di;  // volume left behind, exact
    double best = own * total_ - di * rest, to_score = own, to_vol = rest;
    i32 dest = old;
    if (top > best) {
      const i32 c = slot[std::find(value, value + degree, top) - value];
      dest = c - static_cast<i32>(kLanes);
      best = top;
      to_score = score[c];
      to_vol = vol_[c];
    }
    for (i64 p = 0; p < degree; ++p) score[slot[p]] = 0.0;
    if (best < 0.0 && size_[old] > 1) {
      dest = -1;
      to_score = to_vol = 0.0;
    }
    if ((to_score - own) * total_ <= di * (to_vol - rest)) {
      // Six roundings, each at most eps * di * total, separate the computed
      // margin over the best other group, or over solitude, from the true one.
      const double margin = best - std::max(top, 0.0) - 6.0 * kEps * (di * total_);
      return {false, old, margin - std::fabs(margin) * 2.0 * kEps};
    }
    return {true, dest, 0.0};
  }

  // The best group cannot have changed while twice the drift of any score
  // since the last visit stays below the margin found then.
  bool idle(i32 i) const {
    if (!(margin_[i] > 0.0)) return false;
    const double drift = std::min(degree_[i], changed_[i]);
    return 2.0 * up(up(drift * total_) + up(degree_[i] * up(moved_ - at_[i]))) < margin_[i];
  }

  i64 sweep(const i32* order) {
    i64 moves = 0;
    for (bool again = true; again;) {
      again = false;
      std::fill_n(queued_.data(), n_, u8{1});
      std::copy_n(order, n_, queue_.data());
      tail_ = n_;
      for (i64 head = 0; head < tail_;) {
        if (head + kLater < tail_) expect(queue_[(head + kSoon) & ring_], queue_[(head + kLater) & ring_]);
        const i32 i = queue_[head++ & ring_];
        queued_[i] = 0;
        if (idle(i)) continue;
        const Choice c = visit(i, own_);
        if (c.move) {
          move(i, c.dest);
          ++moves;
          again = true;
        } else {
          margin_[i] = c.margin;
          at_[i] = moved_;
          changed_[i] = 0.0;
        }
      }
    }
    return moves;
  }

  // Rows are met in no particular order; ask for the next ones in good time.
  void expect(i32 soon, i32 later) const {
    __builtin_prefetch(g_.ptr + later);
    for (i64 p = g_.ptr[soon]; p < g_.ptr[soon + 1]; p += 8) __builtin_prefetch(g_.w + p);
    for (i64 p = g_.ptr[soon]; p < g_.ptr[soon + 1]; p += 32) __builtin_prefetch(g_.col + p);
  }

  // Carry out one move and queue the neighbours it leaves outside. The ring has
  // room for every site, and the one that moves has left it: the place behind
  // the last entry is always free.
  void move(i32 i, i32 dest) {
    const u16 old = label_[i];
    const double di = degree_[i];
    if (dest < 0) {
      dest = free_[vacant_ - 1];
      vol(dest) = 0.0;
    }
    if (!size_[dest]) --vacant_;
    label_[i] = static_cast<u16>(dest);
    margin_[i] = 0.0;
    moved_ = up(moved_ + di);
    vol(old) -= di;
    vol(dest) += di;
    ++size_[dest];
    if (!--size_[old]) {
      free_[vacant_++] = old;
      vol(old) = 0.0;
    }
    const i64 begin = g_.ptr[i], degree = g_.ptr[i + 1] - begin;
    const u16* col = g_.col + begin;
    const double* w = g_.w + begin;
    i32* joins = own_.slot.data();
    for (i64 p = 0; p < degree; ++p) {
      const i32 j = col[p];
      changed_[j] += w[p];
      joins[p] = static_cast<i32>(!queued_[j]) & static_cast<i32>(label_[j] != dest);
      queued_[j] |= static_cast<u8>(joins[p]);
    }
    for (i64 p = 0; p < degree; ++p) {
      queue_[tail_ & ring_] = col[p];
      tail_ += joins[p];
    }
  }

  void judge(i64 labels, i64 longest, int threads) {
    std::vector<Tally> tally(static_cast<std::size_t>(std::max(1, threads)));
    parallel_for(n_, 1024, threads, [&](i64 a, i64 b, int slot) {
      Tally& t = tally[static_cast<std::size_t>(slot)];
      t.fit(labels, longest);
      for (i64 i = a; i < b; ++i) margin_[i] = visit(static_cast<i32>(i), t).margin;
    });
  }

  double& vol(i64 c) { return vol_[static_cast<std::size_t>(c + kLanes)]; }
  double vol(i64 c) const { return vol_[static_cast<std::size_t>(c + kLanes)]; }

  void grow() {
    const std::size_t n = static_cast<std::size_t>(n_);
    if (size_.size() >= n) return;
    for (auto* x : {&margin_, &changed_, &at_}) x->resize(n);
    vol_.resize(n + kLanes);
    label_.resize(n);
    size_.resize(n);
    free_.resize(n);
    queued_.resize(n);
    queue_.resize(std::bit_ceil(n));
    ring_ = static_cast<i64>(queue_.size()) - 1;
  }

  Csr g_;
  const double* degree_ = nullptr;
  double total_ = 0.0, moved_ = 0.0;
  i64 n_ = 0, vacant_ = 0, ring_ = 0, tail_ = 0;
  std::vector<double> vol_, margin_, changed_, at_;
  std::vector<u16> label_, free_;
  std::vector<i32> size_, queue_;
  std::vector<u8> queued_;
  Tally own_;
};

// ----------------------------------------------------------------- scratch
// One thread's working memory.
struct Desk {
  std::vector<i32> local;  // place inside the current vertex set, else -1
  std::vector<double> degree, total;
  std::vector<i32> visit, last, groups;
  std::vector<u8> seen, fresh;
  Labels z;
  Mover mover;
};

// Everything the passes of one tiling keep between them, so that its pages are
// brought in once. The induced graphs of disjoint vertex sets share one arena,
// a slice each.
class Workshop {
 public:
  Workshop(i64 n, int threads) : threads(std::max(1, threads)), n_(n), desk_(static_cast<std::size_t>(std::max(1, threads))) {}

  Desk& desk(int slot) {
    auto& d = desk_[static_cast<std::size_t>(slot)];
    if (!d) {
      d = std::make_unique<Desk>();
      d->local.assign(static_cast<std::size_t>(n_), -1);
    }
    return *d;
  }

  // Lay out a slice for every group of sites.
  void plan(const Csr& g, const Members& m) {
    slice_.assign(1, 0);
    for (i32 c = 0; c < m.count(); ++c) {
      i64 contacts = 0;
      for (i64 t = 0; t < m.size(c); ++t) contacts += g.ptr[m.begin(c)[t] + 1] - g.ptr[m.begin(c)[t]];
      slice_.push_back(slice_.back() + contacts);
    }
    if (col_.size() < slice_.back()) {
      col_.reset(slice_.back());
      w_.reset(slice_.back());
    }
    if (ptr_.size() < g.n + m.count()) ptr_.reset(g.n + m.count());
  }
  i64 contacts(i32 c) const { return slice_[static_cast<std::size_t>(c) + 1] - slice_[static_cast<std::size_t>(c)]; }
  std::pair<u16*, double*> row(i32 c) { return {col_.data() + slice_[static_cast<std::size_t>(c)], w_.data() + slice_[static_cast<std::size_t>(c)]}; }

  // Edges inside group c, renumbered 0..size-1 in ascending order.
  Csr induce(const Csr& g, const Members& m, i32 c, int slot) {
    const i32* item = m.begin(c);
    const i64 size = m.size(c), base = slice_[static_cast<std::size_t>(c)];
    i32* local = desk(slot).local.data();
    i64* ptr = ptr_.data() + m.start[static_cast<std::size_t>(c)] + c;
    u16* col = col_.data() + base;
    double* w = w_.data() + base;
    for (i64 t = 0; t < size; ++t) local[item[t]] = static_cast<i32>(t);
    i64 at = 0;
    for (i64 t = 0; t < size; ++t) {
      ptr[t] = at;
      for (i64 p = g.ptr[item[t]]; p < g.ptr[item[t] + 1]; ++p) {
        const i32 j = local[g.col[p]];
        col[at] = static_cast<u16>(j);
        w[at] = g.w[p];
        at += j >= 0;
      }
    }
    ptr[size] = at;
    for (i64 t = 0; t < size; ++t) local[item[t]] = -1;
    return Csr{size, ptr, col, w};
  }

  const int threads;
  Mover mover;  // for whole levels

 private:
  i64 n_;
  std::vector<std::unique_ptr<Desk>> desk_;
  std::vector<i64> slice_;
  Buffer<i64> ptr_;
  Buffer<u16> col_;
  Buffer<double> w_;
};

// ------------------------------------------------------------ contraction
// Quotient mesh. A row lists its groups by the last time a site of theirs was
// met for the first time: the order in which a sparse product P' W P written
// with linked lists emits them, and so the order in which exact ties are met.
inline OwnedCsr contract(const Csr& g, const Labels& z, Workshop& shop) {
  const i32 k = label_count(z);
  const Members m(z.data(), g.n, k);
  const std::vector<i32> order = by_size(m);
  const int threads = g.n > 2048 ? shop.threads : 1;
  shop.plan(g, m);
  OwnedCsr out;
  out.n = k;
  out.ptr.reset(k + 1);
  // Rows are first written to the slice of their group: a row has no more
  // entries than its sites have contacts.
  Pool::instance().run(k, threads, [&](i64 q, int slot) {
    Desk& s = shop.desk(slot);
    if (s.seen.size() < static_cast<std::size_t>(g.n)) s.seen.assign(static_cast<std::size_t>(g.n), 0);
    if (s.total.size() < static_cast<std::size_t>(k)) {
      s.total.assign(static_cast<std::size_t>(k), 0.0);
      s.last.resize(static_cast<std::size_t>(k));
      s.groups.resize(static_cast<std::size_t>(k) + 1);
    }
    const i32 c = order[static_cast<std::size_t>(q)];
    i32 *groups = s.groups.data(), *last = s.last.data();
    double* total = s.total.data();
    u8* seen = s.seen.data();
    i64 count = 0;
    i32 sites = 0;
    auto each = [&](auto&& f) {
      for (i64 t = 0; t < m.size(c); ++t) {
        const i32 i = m.begin(c)[t];
        f(g.ptr[i], g.ptr[i + 1]);
      }
    };
    each([&](i64 begin, i64 end) {
      s.fresh.resize(std::max(s.fresh.size(), static_cast<std::size_t>(end - begin)));
      u8* fresh = s.fresh.data();
      for (i64 p = begin; p < end; ++p) {
        const i32 j = g.col[p], h = z[static_cast<std::size_t>(j)];
        fresh[p - begin] = static_cast<u8>((total[h] == 0.0) * 2 + !seen[j]);
        seen[j] = 1;
        total[h] += g.w[p];
      }
      for (i64 p = begin; p < end; ++p) {
        const i32 h = z[g.col[p]];
        groups[count] = h;
        count += fresh[p - begin] >> 1;
        if (fresh[p - begin] & 1) last[h] = ++sites;
      }
    });
    each([&](i64 begin, i64 end) {
      for (i64 p = begin; p < end; ++p) seen[g.col[p]] = 0;
    });
    std::sort(groups, groups + count, [&](i32 a, i32 b) { return last[a] < last[b]; });
    const auto [col, w] = shop.row(c);
    for (i64 t = 0; t < count; ++t) {
      col[t] = static_cast<u16>(groups[t]);
      w[t] = total[groups[t]];
      total[groups[t]] = 0.0;
    }
    out.ptr[c + 1] = count;
  });
  for (i32 c = 0; c < k; ++c) out.ptr[c + 1] += out.ptr[c];
  out.col.reset(std::max<i64>(1, out.ptr[k]));
  out.w.reset(std::max<i64>(1, out.ptr[k]));
  parallel_for(k, 256, threads, [&](i64 a, i64 b, int) {
    for (i64 c = a; c < b; ++c) {
      const auto [col, w] = shop.row(static_cast<i32>(c));
      std::copy_n(col, out.ptr[c + 1] - out.ptr[c], out.col.data() + out.ptr[c]);
      std::copy_n(w, out.ptr[c + 1] - out.ptr[c], out.w.data() + out.ptr[c]);
    }
  });
  return out;
}

// ------------------------------------------------------- multilevel cycle
// Remembers, per vertex set, an answer that depends only on that set.
struct Memo {
  Labels group;            // partition for which `answer` holds
  std::vector<i64> size;   // members of each group; 0 marks a forgotten one
  Labels answer;

  bool knows(const i32* item, i64 count) const {
    if (group.empty()) return false;
    const i32 c = group[static_cast<std::size_t>(item[0])];
    if (c < 0 || size[static_cast<std::size_t>(c)] != count) return false;
    for (i64 t = 1; t < count; ++t) {
      if (group[static_cast<std::size_t>(item[t])] != c) return false;
    }
    return true;
  }
  void store(const Labels& z, const Members& m, Labels value) {
    group = z;
    size.resize(static_cast<std::size_t>(m.count()));
    for (i32 c = 0; c < m.count(); ++c) size[static_cast<std::size_t>(c)] = m.size(c);
    answer = std::move(value);
  }
};

struct Weighted {  // a mesh with its exact volumes and visiting order
  Csr g;
  std::vector<double> degree;
  std::vector<i32> order;
  double total = 0.0;
  Weighted(const Csr& mesh, int threads) : g(mesh), degree(static_cast<std::size_t>(mesh.n)) {
    row_sums(g, degree.data(), threads);
    order = ascending(degree.data(), g.n);
    for (double v : degree) total += v;
  }
};

// Free moves from given labels or from singletons. `tidy` promises that the
// given labels are already connected and numbered by smallest member.
inline Labels relax(const Weighted& m, const Labels* labels, bool tidy, Workshop& shop) {
  Labels z;
  if (labels) {
    z = *labels;
  } else {
    z.resize(static_cast<std::size_t>(m.g.n));
    std::iota(z.begin(), z.end(), 0);
  }
  const i64 moves = shop.mover.run(m.g, m.degree.data(), m.total, m.order.data(), z.data(), labels != nullptr, shop.threads);
  return tidy && !moves ? z : components(m.g, z, shop.threads);
}

// Moves from singletons that never leave their parent. Until the last line a
// piece is named by its smallest member.
inline Labels relax_inside(const Weighted& m, const Labels& parent, Memo* memo, Workshop& shop) {
  const Members members(parent.data(), m.g.n, label_count(parent));
  const std::vector<i32> order = by_size(members);
  Labels out(static_cast<std::size_t>(m.g.n));
  std::vector<i32> rank(static_cast<std::size_t>(m.g.n));
  for (i64 t = 0; t < m.g.n; ++t) rank[static_cast<std::size_t>(m.order[static_cast<std::size_t>(t)])] = static_cast<i32>(t);
  shop.plan(m.g, members);
  Pool::instance().run(members.count(), m.g.n > 512 ? shop.threads : 1, [&](i64 q, int slot) {
    const i32 c = order[static_cast<std::size_t>(q)];
    const i32* item = members.begin(c);
    const std::size_t size = static_cast<std::size_t>(members.size(c));
    if (size == 1) {
      out[static_cast<std::size_t>(item[0])] = item[0];
      return;
    }
    if (memo && memo->knows(item, members.size(c))) {
      for (std::size_t t = 0; t < size; ++t) out[static_cast<std::size_t>(item[t])] = memo->answer[static_cast<std::size_t>(item[t])];
      return;
    }
    Desk& s = shop.desk(slot);
    const Csr g = shop.induce(m.g, members, c, slot);
    s.degree.resize(std::max(s.degree.size(), size));
    s.visit.resize(size);
    s.z.resize(size);
    for (std::size_t t = 0; t < size; ++t) s.degree[t] = m.degree[static_cast<std::size_t>(item[t])];
    std::iota(s.visit.begin(), s.visit.end(), 0);
    std::sort(s.visit.begin(), s.visit.end(), [&](i32 a, i32 b) { return rank[static_cast<std::size_t>(item[a])] < rank[static_cast<std::size_t>(item[b])]; });
    std::iota(s.z.begin(), s.z.end(), 0);
    s.mover.run(g, s.degree.data(), m.total, s.visit.data(), s.z.data(), false, 1);
    const Labels piece = components(g, s.z, 1);
    i32 next = 0;  // pieces are numbered in the order of their smallest member
    for (std::size_t t = 0; t < size; ++t) {
      if (piece[t] == next) s.visit[static_cast<std::size_t>(next++)] = item[t];
      out[static_cast<std::size_t>(item[t])] = s.visit[static_cast<std::size_t>(piece[t])];
    }
  });
  if (memo) memo->store(parent, members, out);
  number(out);
  return out;
}

// Smaller movable pieces inside each parent, then lift and polish.
inline Labels multilevel(const Weighted& base, const Labels* start, bool tidy, Memo& memo, Workshop& shop) {
  struct Layer {
    OwnedCsr mesh;
    std::unique_ptr<Weighted> level;
    Labels pieces;
  };
  std::vector<Layer> layers;
  Labels labels, z;
  const Labels* given = start;
  for (;;) {
    const Weighted& level = layers.empty() ? base : *layers.back().level;
    z = relax(level, given, given && (tidy || !layers.empty()), shop);
    Labels pieces = relax_inside(level, z, layers.empty() ? &memo : nullptr, shop);
    const i32 k = label_count(pieces);
    if (k == static_cast<i32>(level.g.n)) break;
    labels.assign(static_cast<std::size_t>(k), 0);
    for (i64 i = 0; i < level.g.n; ++i) labels[static_cast<std::size_t>(pieces[static_cast<std::size_t>(i)])] = z[static_cast<std::size_t>(i)];
    Layer next;
    next.mesh = contract(level.g, pieces, shop);
    next.level = std::make_unique<Weighted>(next.mesh.view(), shop.threads);
    next.pieces = std::move(pieces);
    layers.push_back(std::move(next));
    given = &labels;
  }
  while (!layers.empty()) {
    const Labels pieces = std::move(layers.back().pieces);
    layers.pop_back();
    const Weighted& level = layers.empty() ? base : *layers.back().level;
    Labels lifted(static_cast<std::size_t>(level.g.n));
    for (i64 i = 0; i < level.g.n; ++i) lifted[static_cast<std::size_t>(i)] = z[static_cast<std::size_t>(pieces[static_cast<std::size_t>(i)])];
    z = relax(level, &lifted, true, shop);
  }
  return z;
}

}  // namespace fissure
