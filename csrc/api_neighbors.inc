
// ---------------------------------------------------------------- neighbours
// The k nearest references of every query. Both sources share a location and a
// unit; one table searched against itself leaves every row out of its own list.
extern "C" int fissure_nearest(const Source* ref, const Source* query, const double* spread, i64 k, i32* idx, double* d2, int threads) {
  return guard([&] {
    Ranking want;
    want.k = k;
    want.ref_spread = spread;
    if (ref == query) want.query_spread = spread;
    nearest(*ref, *query, &want, 1, threads, [&](int, i64 i, const u32* id, const double* dist, i64 found) {
      for (i64 c = 0; c < found; ++c) {
        idx[i * k + c] = static_cast<i32>(id[c]);
        d2[i * k + c] = dist[c];
      }
    });
  });
}
// Whether the machine has a CUDA driver, and whether a device can be used; the
// second call opens it.
extern "C" int fissure_driver() { return detail::Driver().open(); }
extern "C" int fissure_gpu() { return Gpu::get() != nullptr; }
extern "C" void fissure_gpu_always(int always) {
  gpu_price = always ? 0.0 : 1e11;
  gpu_trip = always ? 0.0 : 1e10;
}
extern "C" void fissure_gpu_tally(i64* out) {
  for (int i = 0; i < 4; ++i) out[i] = gpu_tally[i].exchange(0);
}
