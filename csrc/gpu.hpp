// Neighbour searches with a CUDA device as the filter.
//
// The device forms all products in binary32 and hands back, for every query, a
// few references among which its nearest ones certainly are. They are measured
// and ordered by the code that serves the processor, so a search gives the same
// bits wherever it runs. The driver library is opened when it is first needed;
// nothing is linked and no other runtime is loaded.
#pragma once
#include "nearest.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef near
#undef far
#elif !defined(__APPLE__)
#include <dlfcn.h>
#include <unistd.h>
#endif
#include <mutex>

namespace fissure {

namespace detail {

inline constexpr char kKernels[] =
#include "gpu_kernels.inc"
    ;

// The part of the driver interface that is used.
struct Driver {
  using Address = unsigned long long;
  int (*init)(unsigned) = nullptr;
  int (*device)(int*, int) = nullptr;
  int (*retain)(void**, int) = nullptr;
  int (*current)(void*) = nullptr;
  int (*memory)(std::size_t*, std::size_t*) = nullptr;
  int (*load)(void**, const void*, unsigned, int*, void**) = nullptr;
  int (*function)(void**, void*, const char*) = nullptr;
  int (*allocate)(Address*, std::size_t) = nullptr;
  int (*release)(Address) = nullptr;
  int (*pin)(void**, std::size_t, unsigned) = nullptr;
  int (*unpin)(void*) = nullptr;
  int (*stream)(void**, unsigned) = nullptr;
  int (*upload)(Address, const void*, std::size_t, void*) = nullptr;
  int (*download)(void*, Address, std::size_t, void*) = nullptr;
  int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
  int (*wait)(void*) = nullptr;

  bool open() {
#if defined(__APPLE__)
    return false;
#else
#if defined(_WIN32)
    const HMODULE library = LoadLibraryA("nvcuda.dll");
    const auto find = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(library, name)); };
#else
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    const auto find = [&](const char* name) { return dlsym(library, name); };
#endif
    if (!library) return false;
    bool all = true;
    const auto get = [&](auto& pointer, const char* name) {
      pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(find(name));
      all = all && pointer;
    };
    get(init, "cuInit");
    get(device, "cuDeviceGet");
    get(retain, "cuDevicePrimaryCtxRetain");
    get(current, "cuCtxSetCurrent");
    get(memory, "cuMemGetInfo_v2");
    get(load, "cuModuleLoadDataEx");
    get(function, "cuModuleGetFunction");
    get(allocate, "cuMemAlloc_v2");
    get(release, "cuMemFree_v2");
    get(pin, "cuMemHostAlloc");
    get(unpin, "cuMemFreeHost");
    get(stream, "cuStreamCreate");
    get(upload, "cuMemcpyHtoDAsync_v2");
    get(download, "cuMemcpyDtoHAsync_v2");
    get(launch, "cuLaunchKernel");
    get(wait, "cuStreamSynchronize");
    return all;
#endif
  }
};

}  // namespace detail

// The first device of the machine, opened once. Searches take turns on it.
class Gpu : public detail::Driver {
 public:
  enum Kernel { kProducts, kCandidates, kClosest, kDecide, kKernels };

  // Null when there is no usable device, and in a child of the process that opened it.
  static Gpu* get() {
    static Gpu gpu;
#if !defined(_WIN32) && !defined(__APPLE__)
    if (gpu.owner_ != getpid()) return nullptr;
#endif
    return gpu.ready_ ? &gpu : nullptr;
  }

  // A failure other than a lack of memory is an error of this code.
  static void check(int status) {
    if (status == 2) throw std::bad_alloc();
    if (status) throw std::runtime_error("A call to the CUDA driver failed.");
  }

  void run(Kernel k, void* stream, unsigned width, unsigned height, unsigned shared, void** argument) {
    check(launch(kernel_[k], width, height, 1, 256, 1, 1, shared, stream, argument, nullptr));
  }
  void attach() { check(current(context_)); }

  std::mutex turn;
  void* streams[2] = {};

 private:
  Gpu() {
#if !defined(_WIN32) && !defined(__APPLE__)
    owner_ = getpid();
#endif
    int device_id = 0;
    void* module = nullptr;
    static const char* const names[kKernels] = {"products", "candidates", "closest", "decide"};
    ready_ = open() && !init(0) && !device(&device_id, 0) && !retain(&context_, device_id) && !current(context_) &&
             !load(&module, detail::kKernels, 0, nullptr, nullptr);
    for (int k = 0; k < kKernels && ready_; ++k) ready_ = !function(&kernel_[k], module, names[k]);
    for (void*& s : streams) ready_ = ready_ && !stream(&s, 1);
  }

  void* context_ = nullptr;
  void* kernel_[kKernels] = {};
  bool ready_ = false;
#if !defined(_WIN32) && !defined(__APPLE__)
  int owner_ = 0;
#endif
};

namespace detail {

// Memory on the device, and page-locked memory of the host beside it.
struct Remote {
  Gpu* gpu = nullptr;
  Driver::Address at = 0;
  void* host = nullptr;
  Remote() = default;
  Remote(Gpu& g, std::size_t bytes, bool both) : gpu(&g) {
    if (both) Gpu::check(g.pin(&host, bytes, 0));
    const int status = g.allocate(&at, bytes);
    if (status && host) g.unpin(host), host = nullptr;
    if (status) at = 0;
    Gpu::check(status);
  }
  Remote(Remote&& o) noexcept { swap(o); }
  Remote& operator=(Remote&& o) noexcept {
    swap(o);
    return *this;
  }
  ~Remote() {
    if (host) gpu->unpin(host);
    if (at) gpu->release(at);
  }
  void swap(Remote& o) noexcept {
    std::swap(gpu, o.gpu);
    std::swap(at, o.at);
    std::swap(host, o.host);
  }
  template <class T>
  T* as() const { return static_cast<T*>(host); }
};

}  // namespace detail

// When the device pays. Opening it costs what the processor needs for some 1e11
// products, once: rent until the rent paid would have bought it. A trip to an
// open device costs about 1e10. Tests take them away. And what the device did:
// searches finished and given up, near ties, lists that ran over.
inline double gpu_price = 1e11, gpu_trip = 1e10;
inline std::atomic<double> gpu_rent{0.0};
inline std::atomic<i64> gpu_tally[4];

inline bool gpu_pays(double products) {
  return products >= gpu_trip && gpu_rent.fetch_add(products, std::memory_order_relaxed) + products >= gpu_price;
}

// The search of Nearest on the device.
class NearestRemote {
 public:
  NearestRemote(const Source& ref, const Source& query, const Ranking* want, int wants, int threads)
      : ref_(ref), query_(query), same_(&ref == &query), wants_(wants), threads_(threads), n_((ref.n + 255) / 256 * 256) {
    std::copy_n(want, wants, want_);
    for (int w = 0; w < wants; ++w) most_ = std::max(most_, want[w].k);
  }

  // Calls the sink of Nearest::run. False when the processor should do it all:
  // it may then have been called for some queries, with the same answers.
  template <class Sink>
  bool run(Gpu& gpu, Sink&& sink) {
    if (most_ > kMost) return false;
    std::lock_guard<std::mutex> guard(gpu.turn);
    gpu.attach();
    bool fits = send_references(gpu);
    if (fits && most_ == 1 && !same_) {
      // One answer per query, but for near ties: those get a list as well.
      fits = pass<true>(gpu, nullptr, query_.n, sink);
      if (fits && !near_.empty()) fits = pass<false>(gpu, near_.data(), static_cast<i64>(near_.size()), sink);
    } else if (fits) {
      fits = pass<false>(gpu, nullptr, query_.n, sink);
    }
    ++gpu_tally[fits ? 0 : 1];
    gpu_tally[2] += static_cast<i64>(near_.size());
    gpu_tally[3] += over_;
    return fits;
  }

 private:
  static constexpr i64 kMost = 2048;                // neighbours; beyond, a block's memory would not do
  static constexpr i64 kProducts = i64{1} << 26;    // bytes of scratch per slot (64 MiB)
  static constexpr i64 kSend = i64{1} << 24;        // bytes per transfer

  struct Slot {
    void* stream = nullptr;
    detail::Remote row, margin, work, id, found;
    i64 first = 0, count = 0;
    const u32* list = nullptr;
    i64 query(i64 q) const { return list ? static_cast<i64>(list[q]) : first + q; }
  };
  struct Hand {
    Gauge gauge;
    bool ready = false;
    std::vector<std::pair<double, u32>> exact;
    std::vector<u32> id;
    std::vector<double> dist;
  };

  // Every query, or the listed ones, in batches that the device and the
  // processor work on in turn.
  template <bool kOne, class Sink>
  bool pass(Gpu& gpu, const u32* list, i64 total, Sink& sink) {
    const i64 d = ref_.d, room = kOne ? 1 : 4 * most_ + 512;
    // Queries per batch: what one transfer holds, and the products.
    i64 rows = std::min(total, kSend / 4 / std::max(d, room * wants_));
    const i64 work_row = (kOne ? (n_ / 256) * 3 : n_) * 4;
    rows = std::min(rows, kProducts / std::max<i64>(1, work_row));
    rows = std::max<i64>(1, (rows + 255) / 256) * 256;
    Slot slot[2];
    for (int s = 0; s < 2; ++s) {
      slot[s].stream = gpu.streams[s];
      slot[s].margin = detail::Remote(gpu, static_cast<std::size_t>(rows * wants_) * 4, true);
      if (!same_) slot[s].row = detail::Remote(gpu, static_cast<std::size_t>(rows * d) * 4, true);
      slot[s].work = detail::Remote(gpu, static_cast<std::size_t>(rows * (kOne ? n_ / 256 * 3 : n_)) * 4, false);
      slot[s].id = detail::Remote(gpu, static_cast<std::size_t>(rows * room * wants_) * 4, true);
      if (!kOne) slot[s].found = detail::Remote(gpu, static_cast<std::size_t>(rows * wants_) * 4, true);
    }
    std::vector<Hand> hand(static_cast<std::size_t>(threads_));
    bool fits = true;
    const auto collect = [&](Slot& s) {
      if (!s.count) return;
      Gpu::check(gpu.wait(s.stream));
      if (fits) settle<kOne>(s, rows, room, hand, sink);
      s.count = 0;
      // Ties by the thousand are the business of the processor.
      if (8 * over_ > s.first + rows + 1024) fits = false;
    };
    for (i64 first = 0, turn = 0; first < total && fits; first += rows, ++turn) {
      Slot& s = slot[turn % 2];
      collect(s);
      if (!fits) break;
      s.first = first;
      s.list = list ? list + first : nullptr;
      s.count = std::min(rows, total - first);
      if (send_queries(gpu, s, rows)) {
        launch<kOne>(gpu, s, rows, room);
      } else {
        fits = false;
        s.count = 0;
      }
    }
    for (Slot& s : slot) collect(s);
    return fits;
  }

  // The queries of a batch, coordinate after coordinate, `stride` rows apart.
  void lay_out(const Slot& s, float* out, i64 stride, double* square) const {
    constexpr i64 kSide = 16;  // rows turned at once: one cache line of the result
    const i64 d = ref_.d;
    parallel_for(s.count, kBatch * std::max<i64>(1, 1024 / d), threads_, [&](i64 lo, i64 hi, int) {
      std::vector<double> x(static_cast<std::size_t>(kBatch * d));
      std::vector<float> y(static_cast<std::size_t>(kSide * d));
      for (i64 a = lo; a < hi; a += kBatch) {
        const i64 have = std::min(kBatch, hi - a);
        load_rows(query_, have, [&](i64 t) { return s.query(a + t); }, x.data());
        for (i64 g = 0; g < have; g += kSide) {
          const i64 wide = std::min(kSide, have - g);
          for (i64 t = 0; t < wide; ++t) {
            const double* row = x.data() + (g + t) * d;
            square[a + g + t] = squared_norm(row, d);
            for (i64 h = 0; h < d; ++h) y[static_cast<std::size_t>(h * kSide + t)] = static_cast<float>(row[h]);
          }
          for (i64 h = 0; h < d; ++h) std::copy_n(y.data() + h * kSide, wide, out + h * stride + a + g);
        }
      }
    });
  }

  // The table of references, a pageful at a time. False beyond the range of binary32.
  bool send_references(Gpu& gpu) {
    const i64 d = ref_.d, n = ref_.n;
    std::size_t left = 0, all = 0;
    Gpu::check(gpu.memory(&left, &all));
    if (static_cast<double>(left) < 4.0 * static_cast<double>(n_) * static_cast<double>(d + 2) + 3.0 * static_cast<double>(kProducts) + 1e8) return false;
    table_ = detail::Remote(gpu, static_cast<std::size_t>(n_ * d) * 4, false);
    square_.reset(n);
    // Coordinates [h, h + wide) of all rows at a time keep the host's share small.
    const i64 wide = std::max<i64>(1, std::min(d, kSend / (4 * n_)));
    detail::Remote page(gpu, static_cast<std::size_t>(n_ * wide) * 4, true);
    for (i64 h0 = 0; h0 < d; h0 += wide) {
      const i64 have = std::min(wide, d - h0);
      float* out = page.as<float>();
      parallel_for(n, std::max<i64>(16, 65536 / d), threads_, [&](i64 a, i64 b, int) {
        std::vector<double> x(static_cast<std::size_t>(d));
        for (i64 i = a; i < b; ++i) {
          load_normalized(ref_, i, x.data());
          if (!h0) square_[i] = squared_norm(x.data(), d);
          for (i64 h = 0; h < have; ++h) out[h * n_ + i] = static_cast<float>(x[static_cast<std::size_t>(h0 + h)]);
        }
      });
      for (i64 h = 0; h < have; ++h) std::fill(out + h * n_ + n, out + (h + 1) * n_, 0.0f);
      Gpu::check(gpu.upload(table_.at + static_cast<std::size_t>(h0 * n_) * 4, out, static_cast<std::size_t>(have * n_) * 4, gpu.streams[0]));
      Gpu::check(gpu.wait(gpu.streams[0]));
    }
    // The bounds of Filter::pack_references, over all references at once.
    constexpr double u = 1.0 / (1 << 24);
    const double steps = static_cast<double>(d + 4);
    double top = 0.0;
    for (i64 i = 0; i < n; ++i) top = std::max(top, square_[i]);
    slope_ = 2.0 * u * steps * std::sqrt(top) + kFloatMin;
    for (int w = 0; w < wants_; ++w) {
      bias_[w] = detail::Remote(gpu, static_cast<std::size_t>(n_) * 4, true);
      float* out = bias_[w].as<float>();
      double half = 0.0;
      for (i64 i = 0; i < n; ++i) {
        const double v = 0.5 * (square_[i] + (want_[w].ref_spread ? want_[w].ref_spread[i] : 0.0));
        half = std::max(half, v);
        out[i] = static_cast<float>(v);
      }
      std::fill(out + n, out + n_, 3.4e38f);
      if (!(half < 1e30)) return false;
      base_[w] = 4.0 * u * half + steps * kFloatMin;
      Gpu::check(gpu.upload(bias_[w].at, out, static_cast<std::size_t>(n_) * 4, gpu.streams[0]));
    }
    Gpu::check(gpu.wait(gpu.streams[0]));
    return true;
  }

  // The queries of a batch and twice the error of their scores.
  bool send_queries(Gpu& gpu, Slot& s, i64 rows) {
    const i64 d = ref_.d, count = s.count;
    std::vector<double> own(static_cast<std::size_t>(count));
    if (same_) {
      std::copy_n(square_.data() + s.first, count, own.data());
    } else {
      float* out = s.row.as<float>();
      if (count < rows) std::fill_n(out, rows * d, 0.0f);
      lay_out(s, out, rows, own.data());
      Gpu::check(gpu.upload(s.row.at, out, static_cast<std::size_t>(rows * d) * 4, s.stream));
    }
    bool finite = true;
    float* margin = s.margin.as<float>();
    for (int w = 0; w < wants_; ++w) {
      for (i64 q = 0; q < count; ++q) {
        const double square = own[static_cast<std::size_t>(q)], all = square + (want_[w].query_spread ? want_[w].query_spread[s.query(q)] : 0.0);
        finite = finite && all < 1e30;
        const double wide = (slope_ * std::sqrt(square) + base_[w] + 2.0 * kEps * static_cast<double>(d + 4) * all) * 1.001;
        margin[w * rows + q] = detail::round_up(2.001 * wide);
      }
    }
    Gpu::check(gpu.upload(s.margin.at, margin, static_cast<std::size_t>(rows * wants_) * 4, s.stream));
    return finite;
  }

  template <bool kOne>
  void launch(Gpu& gpu, Slot& s, i64 rows, i64 room) {
    const i64 count = s.count;
    int d = static_cast<int>(ref_.d), n = static_cast<int>(ref_.n), queries = static_cast<int>(count);
    long long wide = n_, stride = same_ ? n_ : rows;
    auto from = same_ ? table_.at + static_cast<std::size_t>(s.first) * 4 : s.row.at;
    const unsigned across = static_cast<unsigned>(n_ / 256), down = static_cast<unsigned>((count + 63) / 64);
    if (kOne) {
      void* a[] = {&from, &stride, &table_.at, &bias_[0].at, &wide, &n, &d, &s.work.at};
      gpu.run(Gpu::kClosest, s.stream, across, down, 0, a);
      int columns = static_cast<int>(across);
      void* b[] = {&s.work.at, &columns, &queries, &s.margin.at, &s.id.at};
      gpu.run(Gpu::kDecide, s.stream, static_cast<unsigned>((count + 255) / 256), 1, 0, b);
      Gpu::check(gpu.download(s.id.host, s.id.at, static_cast<std::size_t>(count) * 4, s.stream));
      return;
    }
    // Twice as many sets as neighbours wanted give a bar close to the final one.
    const i64 parts = std::max<i64>(1, (2 * most_ + 255) / 256);
    void* a[] = {&from, &stride, &table_.at, &wide, &d, &s.work.at};
    gpu.run(Gpu::kProducts, s.stream, across, down, 0, a);
    for (int w = 0; w < wants_; ++w) {
      int self = same_ ? static_cast<int>(s.first) : -1, k = static_cast<int>(want_[w].k), p = static_cast<int>(parts), r = static_cast<int>(room);
      auto margin = s.margin.at + static_cast<std::size_t>(w * rows) * 4, id = s.id.at + static_cast<std::size_t>(w * rows * room) * 4;
      auto found = s.found.at + static_cast<std::size_t>(w * rows) * 4;
      void* b[] = {&s.work.at, &bias_[w].at, &wide, &n, &margin, &self, &k, &p, &r, &id, &found};
      const unsigned shared = static_cast<unsigned>(4 * (258 + std::max<i64>(256 * parts, 2 * room)));
      gpu.run(Gpu::kCandidates, s.stream, static_cast<unsigned>(count), 1, shared, b);
      Gpu::check(gpu.download(s.id.as<u32>() + w * rows * room, id, static_cast<std::size_t>(count * room) * 4, s.stream));
      Gpu::check(gpu.download(s.found.as<u32>() + w * rows, found, static_cast<std::size_t>(count) * 4, s.stream));
    }
  }

  // Measure what the device proposed. A list that ran over is replaced by all
  // references.
  template <bool kOne, class Sink>
  void settle(const Slot& s, i64 rows, i64 room, std::vector<Hand>& hand, Sink& sink) {
    const u32* listed = s.id.as<u32>();
    if (kOne) {
      for (i64 q = 0; q < s.count; ++q) {
        if (listed[q] >> 31) near_.push_back(static_cast<u32>(s.query(q)));
      }
    } else {
      for (int w = 0; w < wants_; ++w) {
        for (i64 q = 0; q < s.count; ++q) over_ += s.found.as<u32>()[w * rows + q] > static_cast<u32>(room);
      }
    }
    parallel_for(s.count, 64, threads_, [&](i64 a, i64 b, int slot) {
      Hand& h = hand[static_cast<std::size_t>(slot)];
      if (!h.ready) h.gauge = Gauge(query_, ref_);
      h.ready = true;
      for (i64 q = a; q < b && kOne && want_[0].measured; ++q) {
        h.gauge.await(s.query(q));
        h.gauge.expect(listed[q] & 0x7fffffffu);
      }
      for (i64 q = a; q < b; ++q) {
        if (kOne && listed[q] >> 31) continue;
        const u32 i = static_cast<u32>(s.query(q));
        if (kOne && !want_[0].measured) {
          sink(0, static_cast<i64>(i), listed + q, nullptr, i64{1});
          continue;
        }
        for (int w = 0; w < wants_; ++w) {
          const i64 count = kOne ? 1 : static_cast<i64>(s.found.as<u32>()[w * rows + q]);
          measure(w, i, count > room ? ref_.n : count, count > room, listed + (w * rows + q) * room, h);
          sink(w, static_cast<i64>(i), h.id.data(), h.dist.data(), static_cast<i64>(h.id.size()));
        }
      }
    });
  }

  void measure(int w, u32 i, i64 count, bool all, const u32* id, Hand& h) const {
    const double* rs = want_[w].ref_spread;
    const double qs = want_[w].query_spread ? want_[w].query_spread[i] : 0.0;
    h.gauge.stand(i);
    h.exact.clear();
    for (i64 p = 0; p < count; ++p) {
      const u32 j = all ? static_cast<u32>(p) : id[p];
      if (all && same_ && j == i) continue;
      if (!all && p + 8 < count) h.gauge.expect(id[p + 8]);
      h.exact.emplace_back(h.gauge(j) + (rs ? qs + rs[j] : qs), j);
    }
    const i64 k = std::min(want_[w].k, static_cast<i64>(h.exact.size()));
    if (static_cast<i64>(h.exact.size()) > k) std::nth_element(h.exact.begin(), h.exact.begin() + k, h.exact.end());
    std::sort(h.exact.begin(), h.exact.begin() + k);
    h.id.resize(static_cast<std::size_t>(k));
    h.dist.resize(static_cast<std::size_t>(k));
    for (i64 c = 0; c < k; ++c) {
      h.id[static_cast<std::size_t>(c)] = h.exact[static_cast<std::size_t>(c)].second;
      h.dist[static_cast<std::size_t>(c)] = h.exact[static_cast<std::size_t>(c)].first;
    }
  }

  const Source& ref_;
  const Source& query_;
  bool same_;
  int wants_, threads_;
  Ranking want_[2];
  i64 n_, most_ = 0, over_ = 0;  // queries whose list ran over
  std::vector<u32> near_;        // queries whose nearest reference is not certain
  detail::Remote table_, bias_[2];
  Buffer<double> square_;
  double slope_ = 0.0, base_[2] = {0.0, 0.0};
};

// The k nearest references of every query: on the device if one is asked for
// and the work is worth it. The answer is the same.
template <class Sink>
void nearest(const Source& ref, const Source& query, const Ranking* want, int wants, int threads, Sink&& sink) {
  if (ref.device && gpu_pays(static_cast<double>(ref.n) * static_cast<double>(query.n) * static_cast<double>(ref.d))) {
    Gpu* gpu = Gpu::get();
    if (gpu) {
      try {
        if (NearestRemote(ref, query, want, wants, threads).run(*gpu, sink)) return;
      } catch (const std::bad_alloc&) {  // the device is full
      }
    }
  }
  Nearest(ref, query, want, wants, threads).run(sink);
}

}  // namespace fissure
