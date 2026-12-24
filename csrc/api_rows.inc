
// ---------------------------------------------------------------------- rows
extern "C" int fissure_extent(const Source* s, double* low, double* high, i32* finite, int threads) {
  return guard([&] { *finite = extent(*s, low, high, threads); });
}
extern "C" int fissure_totals(const Source* s, i64* sums, int threads) {
  return guard([&] { exact_sums(*s, sums, threads); });
}
extern "C" int fissure_order(const Source* s, u32* order, u8* repeated, int threads) {
  return guard([&] { canonical_order(*s, order, repeated, threads); });
}
extern "C" int fissure_digest(const Source* s, u64* out, int threads) {
  return guard([&] { *out = digest(*s, threads); });
}
// All rows, normalized.
extern "C" int fissure_load(const Source* s, double* out, int threads) {
  return guard([&] {
    parallel_for(s->n, std::max<i64>(1, 65536 / std::max<i64>(1, s->d)), threads, [&](i64 a, i64 b, int) {
      for (i64 i = a; i < b; ++i) load_normalized(*s, i, out + i * s->d);
    });
  });
}
extern "C" int fissure_sums(const Source* s, const i32* label, const i64* count, i64 k, double* sums, double* mass, int threads) {
  return guard([&] { group_sums(*s, label, count, k, sums, mass, threads); });
}
extern "C" int fissure_landmarks(const Source* s, const u32* rows, i64 atoms, i64 charts, i64 capacity, i64* chosen, int threads) {
  return guard([&] { landmarks(*s, rows, atoms, charts, capacity, chosen, threads); });
}
extern "C" int fissure_quadrature(const Source* s, const u32* order, const i64* starts, i64 atoms, i64 observations, const i64* chosen,
                                  i64 capacity, i64 whole, double* table, u32* place, i64* mass, double* spread, u16* owner, int threads) {
  return guard([&] { quadrature(*s, order, starts, atoms, observations, chosen, capacity, whole != 0, table, place, mass, spread, owner, threads); });
}

// Directions in which the rows vary: squared singular values, ascending, and,
// when there are fewer than d of them, an orthonormal basis (d x r).
extern "C" i64 fissure_span(const Source* s, const u32* rows, i64 n, double* value, double* axes, int threads) {
  i64 rank = -1;
  guard([&] {
    Buffer<double> basis;
    rank = span(n, s->d, [&](i64 a, i64 b, double* x) {
      for (i64 i = a; i < b; ++i) load_normalized(*s, rows[i], x + (i - a) * s->d);
    }, value, basis, threads);
    if (basis.size()) std::copy_n(basis.data(), basis.size(), axes);
  });
  return rank;
}

