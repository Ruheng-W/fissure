
// --------------------------------------------------------------------- dense
extern "C" int fissure_product(const double* x, i64 m, i64 d, const double* w, i64 p, double* out, int threads) {
  return guard([&] { product(x, m, d, w, p, out, threads); });
}
extern "C" int fissure_eigen(const double* a, i64 m, double* value, double* vectors, int threads) {
  return guard([&] {
    Buffer<double> copy(m * m);
    std::copy_n(a, m * m, copy.data());
    symmetric_eigen(copy.data(), m, value, vectors, threads);
  });
}
extern "C" i64 fissure_svd(const double* t, i64 m, i64 n, double* u, double* s, double* v, int threads) {
  i64 rank = -1;
  guard([&] { rank = thin_svd(t, m, n, u, s, v, threads); });
  return rank;
}

// x' S x for a symmetric matrix.
extern "C" int fissure_form(const double* s, i64 d, const double* x, double* out, int threads) {
  return guard([&] {
    *out = parallel_sum(d, std::max<i64>(1, (i64{1} << 16) / d), threads, [&](i64 a, i64 b) {
      double sum = 0.0;
      for (i64 i = a; i < b; ++i) sum += x[i] * dot(s + i * d, x, d);
      return sum;
    });
  });
}
extern "C" int fissure_inner(const double* a, const double* b, i64 n, double* out, int threads) {
  return guard([&] { *out = parallel_sum(n, i64{1} << 16, threads, [&](i64 lo, i64 hi) { return dot(a + lo, b + lo, hi - lo); }); });
}
// out = a + b + w c c' for d x d matrices.
extern "C" int fissure_join(const double* a, const double* b, double w, const double* c, i64 d, double* out, int threads) {
  return guard([&] {
    parallel_for(d, std::max<i64>(1, (i64{1} << 16) / d), threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) {
        const double f = w * c[i];
        for (i64 j = 0; j < d; ++j) out[i * d + j] = a[i * d + j] + b[i * d + j] + f * c[j];
      }
    });
  });
}
// Angular covariance T = S / tr S of S = a + b + iso I and what the subspace of
// `axes` (r x d) misses of it: shape = axes T axes', the squared norm and the
// trace of T - axes' shape axes, |S|^2 and |S - (tr S / d) I|^2. The remainder
// is measured directly, even when the subspace carries nearly all of T.
extern "C" int fissure_shape(const double* a, const double* b, double iso, double trace, const double* axes, i64 r, i64 d, double* shape,
                             double* out, int threads) {
  return guard([&] {
    Buffer<double> t(d * d), seen(std::max<i64>(1, r * d)), turned(std::max<i64>(1, r * d)), upright(std::max<i64>(1, r * d)), inside(d * d);
    const i64 grain = std::max<i64>(1, (i64{1} << 16) / d);
    parallel_for(d, grain, threads, [&](i64 lo, i64 hi, int) {
      for (i64 i = lo; i < hi; ++i) {
        for (i64 j = 0; j < d; ++j) t[i * d + j] = a[i * d + j] + b[i * d + j];
        t[i * d + i] += iso;
      }
    });
    out[0] = parallel_sum(d * d, i64{1} << 16, threads, [&](i64 lo, i64 hi) { return squared_norm(t.data() + lo, hi - lo); });
    const double level = trace / static_cast<double>(d);
    out[1] = parallel_sum(d, grain, threads, [&](i64 lo, i64 hi) {
      double sum = 0.0;
      for (i64 i = lo; i < hi; ++i) {
        const double* row = t.data() + i * d;
        const double here = row[i] - level;
        sum += squared_norm(row, i) + here * here + squared_norm(row + i + 1, d - i - 1);
      }
      return sum;
    });
    if (r) {
      for (i64 i = 0; i < r; ++i) {
        for (i64 h = 0; h < d; ++h) upright[h * r + i] = axes[i * d + h];
      }
      product(axes, r, d, t.data(), d, seen.data(), threads);
      product(seen.data(), r, d, upright.data(), r, shape, threads);
      product(shape, r, r, axes, d, turned.data(), threads);
      product(upright.data(), d, r, turned.data(), d, inside.data(), threads);
    }
    for (i64 e = 0; e < r * r; ++e) shape[e] /= trace;
    out[2] = out[3] = 0.0;
    if (r == d) return;
    out[2] = parallel_sum(d * d, i64{1} << 16, threads, [&](i64 lo, i64 hi) {
      double sum = 0.0;
      for (i64 e = lo; e < hi; ++e) {
        const double rest = (t[e] - inside[e]) / trace;
        sum += rest * rest;
      }
      return sum;
    });
    for (i64 i = 0; i < d; ++i) out[3] += (t[i * d + i] - inside[i * d + i]) / trace;
  });
}
