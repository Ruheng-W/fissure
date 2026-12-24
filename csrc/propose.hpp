// Connected proposals: modularity tiles, then conditional-information splits.
#pragma once
#include "sweep.hpp"

namespace fissure {

// Round weights up to integers that sum to about 2^52.
inline void to_integers(double* w, i64 count, int threads) {
  const double total = parallel_sum(count, 1 << 14, threads, [&](i64 a, i64 b) {
    double s = 0.0;
    for (i64 p = a; p < b; ++p) s += w[p];
    return s;
  });
  const double scale = static_cast<double>(i64{1} << 52) / total;
  parallel_for(count, 1 << 14, threads, [&](i64 a, i64 b, int) {
    for (i64 p = a; p < b; ++p) w[p] = std::ceil(w[p] * scale);
  });
}

// Bipartitions of many groups at once.
class Splitter {
 public:
  explicit Splitter(int threads) : sweep_(static_cast<std::size_t>(std::max(1, threads))) {}

  // The side to cut off every group that a bipartition improves, or nothing.
  // skip(c) marks groups already known to be whole.
  template <class Skip>
  std::vector<std::vector<i32>> run(const Csr& mesh, const double* degree, double total, const Members& members, Rule rule,
                                    Workshop& shop, Skip&& skip) {
    const i32 k = members.count();
    std::vector<std::vector<i32>> side(static_cast<std::size_t>(k));
    std::vector<i64> work;
    std::vector<i32> group;
    shop.plan(mesh, members);
    for (i32 c = 0; c < k; ++c) {
      if (members.size(c) == 1 || skip(c)) continue;
      group.push_back(c);
      work.push_back(shop.contacts(c));
    }
    deal(work, i64{1} << 15, shop.threads, [&](i64 q, int slot, int team) {
      const i32 c = group[static_cast<std::size_t>(q)];
      const i32* item = members.begin(c);
      const Csr sub = shop.induce(mesh, members, c, slot);
      Desk& s = shop.desk(slot);
      s.degree.resize(std::max(s.degree.size(), static_cast<std::size_t>(sub.n)));
      for (i64 t = 0; t < sub.n; ++t) s.degree[static_cast<std::size_t>(t)] = degree[item[t]];
      auto& sweep = sweep_[static_cast<std::size_t>(slot)];
      if (!sweep) sweep = std::make_unique<Sweep>();
      const i64 end = sweep->run(sub, s.degree.data(), total, rule, team, s.visit);
      for (i64 t = 0; t < end; ++t) side[static_cast<std::size_t>(c)].push_back(item[s.visit[static_cast<std::size_t>(t)]]);
    });
    return side;
  }

 private:
  std::vector<std::unique_ptr<Sweep>> sweep_;
};

// Give every cut-off side a label of its own; returns the new label count.
inline i32 cut_off(const std::vector<std::vector<i32>>& side, Labels& z) {
  i32 fresh = static_cast<i32>(side.size());
  for (const auto& s : side) {
    for (i32 i : s) z[static_cast<std::size_t>(i)] = fresh;
    fresh += !s.empty();
  }
  return fresh;
}

// Fixed point of both block moves and spectral bipartitions.
inline Labels tile(const Csr& mesh, int threads) {
  const Weighted base(mesh, threads);
  Workshop shop(mesh.n, threads);
  Splitter splitter(threads);
  Memo pieces, whole;
  Labels z = multilevel(base, nullptr, true, pieces, shop);
  for (bool tidy = true;; tidy = false) {
    for (Labels next; (next = multilevel(base, &z, tidy, pieces, shop)) != z; tidy = true) z = std::move(next);
    const Members members(z.data(), mesh.n, label_count(z));
    const auto side = splitter.run(mesh, base.degree.data(), base.total, members, Rule::kModularity, shop,
                                   [&](i32 c) { return whole.knows(members.begin(c), members.size(c)); });
    whole.store(z, members, {});
    if (cut_off(side, z) == members.count()) return z;
    for (std::size_t c = 0; c < side.size(); ++c) {
      if (!side[c].empty()) whole.size[c] = 0;
    }
  }
}

// Labels numbered by smallest member. `state` separates pilot supports.
inline Labels propose(const Csr& g, const i64* state, int threads) {
  const i64 n = g.n;
  std::vector<double> degree(static_cast<std::size_t>(n));
  row_sums(g, degree.data(), threads);
  double total = 0.0;
  for (double v : degree) total += v;

  // Modularity tiles inside every connected part of every state.
  Labels labels(static_cast<std::size_t>(n), 0);
  if (state) {
    for (i64 i = 0; i < n; ++i) labels[static_cast<std::size_t>(i)] = static_cast<i32>(state[i]);
  }
  labels = components(g, labels, threads);
  {
    const Members members(labels.data(), n, label_count(labels));
    const std::vector<i32> order = by_size(members);
    std::vector<Labels> local(order.size());
    {
      Workshop shop(n, threads);
      shop.plan(g, members);
      std::vector<Csr> part(order.size());
      Pool::instance().run(members.count(), threads, [&](i64 q, int slot) {
        const i32 c = order[static_cast<std::size_t>(q)];
        part[static_cast<std::size_t>(c)] = shop.induce(g, members, c, slot);
        to_integers(shop.row(c).second, part[static_cast<std::size_t>(c)].ptr[members.size(c)], threads);
      });
      Pool::instance().run(members.count(), threads, [&](i64 q, int) {
        const std::size_t c = static_cast<std::size_t>(order[static_cast<std::size_t>(q)]);
        local[c] = part[c].n == 1 ? Labels{0} : tile(part[c], threads);
      });
    }
    i32 offset = 0;
    for (i32 c = 0; c < members.count(); ++c) {
      const Labels& z = local[static_cast<std::size_t>(c)];
      for (i64 t = 0; t < members.size(c); ++t) labels[static_cast<std::size_t>(members.begin(c)[t])] = z[static_cast<std::size_t>(t)] + offset;
      offset += label_count(z);
    }
  }

  // Split each connected piece until no conditional split pays for its cut.
  labels = components(g, labels, threads);
  Workshop shop(n, threads);
  Splitter splitter(threads);
  std::vector<u8> open(static_cast<std::size_t>(label_count(labels)), 1);
  for (;;) {
    const Members members(labels.data(), n, label_count(labels));
    const auto side = splitter.run(g, degree.data(), total, members, Rule::kInformation, shop,
                                   [&](i32 c) { return !open[static_cast<std::size_t>(c)]; });
    Labels next = labels;
    if (cut_off(side, next) == members.count()) return labels;
    next = components(g, next, threads);
    open.assign(static_cast<std::size_t>(label_count(next)), 0);
    for (i64 i = 0; i < n; ++i) {
      if (!side[static_cast<std::size_t>(labels[static_cast<std::size_t>(i)])].empty()) open[static_cast<std::size_t>(next[static_cast<std::size_t>(i)])] = 1;
    }
    labels = std::move(next);
  }
}

}  // namespace fissure
