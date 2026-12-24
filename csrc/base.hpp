// Threads, scratch memory and vector types shared by every kernel.
//
// Determinism rule: no result may depend on the number of threads or on the
// vector width. Work is split into fixed chunks, each chunk writes its own
// output slice, and any floating-point reduction adds chunk totals in order.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <sys/mman.h>
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#endif
// a * b + c rounded once, lane by lane, on processors other than x86.
#if defined(__has_builtin)
#if __has_builtin(__builtin_elementwise_fma)
#define FISSURE_FMA(a, b, c) __builtin_elementwise_fma(a, b, c)
#endif
#endif

namespace fissure {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kTiny = std::numeric_limits<double>::min();
constexpr float kFloatMax = std::numeric_limits<float>::max();
constexpr float kFloatMin = std::numeric_limits<float>::min();
constexpr float kFloatEps = std::numeric_limits<float>::epsilon();

inline void relax_cpu() {
#if defined(__x86_64__)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#endif
}

// ------------------------------------------------------------------ memory
// Large scratch goes straight to the operating system and straight back, so
// a finished stage never stays in the resident set of the next one.
template <class T>
class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(i64 n) { reset(n); }
  Buffer(Buffer&& o) noexcept { swap(o); }
  Buffer& operator=(Buffer&& o) noexcept {
    Buffer t(std::move(o));
    swap(t);
    return *this;
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { release(); }

  void reset(i64 n) {
    release();
    if (n <= 0) return;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(T);
#if defined(__unix__) || defined(__APPLE__)
    if (bytes >= kMapBytes) {
      void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED) throw std::bad_alloc();
      data_ = static_cast<T*>(p);
      size_ = n;
      mapped_ = true;
      return;
    }
#endif
    data_ = static_cast<T*>(::operator new(bytes, std::align_val_t(64)));
    std::memset(static_cast<void*>(data_), 0, bytes);
    size_ = n;
    mapped_ = false;
  }
  void release() {
    if (!data_) return;
#if defined(__unix__) || defined(__APPLE__)
    if (mapped_) {
      munmap(static_cast<void*>(data_), static_cast<std::size_t>(size_) * sizeof(T));
      data_ = nullptr;
      size_ = 0;
      return;
    }
#endif
    ::operator delete(static_cast<void*>(data_), std::align_val_t(64));
    data_ = nullptr;
    size_ = 0;
  }
  void swap(Buffer& o) noexcept {
    std::swap(data_, o.data_);
    std::swap(size_, o.size_);
    std::swap(mapped_, o.mapped_);
  }
  void fill(T v) { std::fill(data_, data_ + size_, v); }
  T* data() { return data_; }
  const T* data() const { return data_; }
  i64 size() const { return size_; }
  T& operator[](i64 i) { return data_[i]; }
  const T& operator[](i64 i) const { return data_[i]; }
  T* begin() { return data_; }
  T* end() { return data_ + size_; }

 private:
  static constexpr std::size_t kMapBytes = 1u << 18;
  T* data_ = nullptr;
  i64 size_ = 0;
  bool mapped_ = false;
};

// ----------------------------------------------------------------- threads
inline double seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Lock-step phases of one team. Waits are short: spin, then give way.
class Barrier {
 public:
  explicit Barrier(int size) : size_(size) {}
  void wait() {
    if (size_ == 1) return;
    const u32 phase = phase_.load(std::memory_order_relaxed);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == size_) {
      arrived_.store(0, std::memory_order_relaxed);
      phase_.store(phase + 1, std::memory_order_release);
      return;
    }
    int spins = 0;
    while (phase_.load(std::memory_order_acquire) == phase) {
      if (++spins < 20000) relax_cpu();
      else std::this_thread::yield();
    }
  }

 private:
  const int size_;
  alignas(64) std::atomic<int> arrived_{0};
  alignas(64) std::atomic<u32> phase_{0};
};

// One persistent team per process. The caller always works on its own job,
// idle workers join any open job, and a nested job is just another open job.
class Pool {
 public:
  static Pool& instance() {
    std::lock_guard<std::mutex> guard(gate());
    Pool*& p = slot();
    if (!p) {
      p = new Pool();  // never destroyed: workers may still sleep at exit
#if defined(__unix__) || defined(__APPLE__)
      static bool hooked = false;
      if (!hooked) {
        hooked = true;
        pthread_atfork(nullptr, nullptr, [] { slot() = nullptr; new (&gate()) std::mutex(); });
      }
#endif
    }
    return *p;
  }

  // body(chunk, slot): slot < threads is unique among concurrent callers.
  template <class F>
  void run(i64 chunks, int threads, F&& body) {
    if (chunks <= 0) return;
    if (threads <= 1 || chunks == 1) {
      for (i64 c = 0; c < chunks; ++c) body(c, 0);
      return;
    }
    using Body = std::remove_reference_t<F>;
    Job job;
    job.call = [](void* ctx, i64 c, int s) { (*static_cast<Body*>(ctx))(c, s); };
    job.ctx = const_cast<void*>(static_cast<const void*>(std::addressof(body)));
    job.chunks = chunks;
    job.helpers = static_cast<int>(std::min<i64>(threads - 1, chunks - 1));
    open(job, threads - 1);
    work(job, 0);
    close(job);
    if (job.error) std::rethrow_exception(job.error);
  }

  // body(rank, size, barrier) once on the caller and on every idle worker that
  // takes one of threads - 1 seats. Members may wait for each other, so the
  // size is settled before anyone starts. The body must not throw.
  template <class F>
  void team(int threads, F&& body) {
    const i64 seats = threads > 1 ? std::min<i64>(threads - 1, idle(threads - 1)) : 0;
    if (!seats) {
      Barrier alone(1);
      body(0, 1, alone);
      return;
    }
    using Body = std::remove_reference_t<F>;
    struct Crew {
      Body* body;
      Barrier* barrier = nullptr;
      std::atomic<int> size{0};
    } crew{std::addressof(body)};
    Job job;
    job.call = [](void* ctx, i64 seat, int) {
      Crew& c = *static_cast<Crew*>(ctx);
      int size, spins = 0;
      while (!(size = c.size.load(std::memory_order_acquire))) {
        if (++spins < 20000) relax_cpu();
        else std::this_thread::yield();
      }
      (*c.body)(static_cast<int>(seat) + 1, size, *c.barrier);
    };
    job.ctx = &crew;
    job.chunks = seats;
    job.helpers = static_cast<int>(seats);
    open(job, static_cast<int>(seats));
    const double start = seconds();
    while (job.next.load(std::memory_order_relaxed) < seats && seconds() - start < kPatience) relax_cpu();
    const int size = static_cast<int>(std::min(seats, job.next.exchange(seats, std::memory_order_acq_rel))) + 1;
    Barrier barrier(size);
    crew.barrier = &barrier;
    crew.size.store(size, std::memory_order_release);
    body(0, size, barrier);
    close(job);
  }

 private:
  static constexpr double kIdle = 1e-2;      // seconds a worker stays awake without work
  static constexpr double kPatience = 1e-3;  // seconds a leader waits for its members
  struct Job {
    void (*call)(void*, i64, int) = nullptr;
    void* ctx = nullptr;
    i64 chunks = 0;
    int helpers = 0;
    int joined = 0;  // guarded by lock_
    std::atomic<i64> next{0};
    std::atomic<int> inside{0};
    std::exception_ptr error;
    std::mutex error_lock;
    Job* prev = nullptr;
    Job* after = nullptr;
  };

  static std::mutex& gate() {
    static std::mutex m;
    return m;
  }
  static Pool*& slot() {
    static Pool* p = nullptr;
    return p;
  }

  static void work(Job& job, int slot) {
    try {
      for (i64 c; (c = job.next.fetch_add(1, std::memory_order_relaxed)) < job.chunks;) job.call(job.ctx, c, slot);
    } catch (...) {
      std::lock_guard<std::mutex> guard(job.error_lock);
      if (!job.error) job.error = std::current_exception();
      job.next.store(job.chunks);
    }
  }

  // Workers without a job, once there are at least `wanted` of them in all.
  int idle(int wanted) {
    std::lock_guard<std::mutex> guard(lock_);
    hire(wanted);
    return idle_;
  }
  void hire(int wanted) {
    while (static_cast<int>(workers_.size()) < wanted) {
      workers_.emplace_back([this] { loop(); });
      ++idle_;
    }
  }

  void open(Job& job, int wanted) {
    {
      std::lock_guard<std::mutex> guard(lock_);
      hire(wanted);
      job.after = head_;
      if (head_) head_->prev = &job;
      head_ = &job;
    }
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) epoch_.notify_all();
  }

  void close(Job& job) {
    {
      std::lock_guard<std::mutex> guard(lock_);
      if (job.prev) job.prev->after = job.after;
      if (job.after) job.after->prev = job.prev;
      if (head_ == &job) head_ = job.after;
    }
    int spins = 0;
    while (job.inside.load(std::memory_order_acquire) > 0) {
      if (++spins < 4096) relax_cpu();
      else std::this_thread::yield();
    }
  }

  Job* join(int& slot) {
    std::lock_guard<std::mutex> guard(lock_);
    for (Job* j = head_; j; j = j->after) {
      if (j->joined < j->helpers && j->next.load(std::memory_order_relaxed) < j->chunks) {
        slot = ++j->joined;
        j->inside.fetch_add(1, std::memory_order_relaxed);
        --idle_;
        return j;
      }
    }
    return nullptr;
  }

  void loop() {
    for (;;) {
      const u32 seen = epoch_.load(std::memory_order_seq_cst);
      int slot = 0;
      if (Job* j = join(slot)) {
        work(*j, slot);
        {
          std::lock_guard<std::mutex> guard(lock_);
          ++idle_;
        }
        j->inside.fetch_sub(1, std::memory_order_release);
        continue;
      }
      const double start = seconds();
      do {
        for (int i = 0; i < 64 && epoch_.load(std::memory_order_relaxed) == seen; ++i) relax_cpu();
      } while (epoch_.load(std::memory_order_relaxed) == seen && seconds() - start < kIdle);
      if (epoch_.load(std::memory_order_seq_cst) != seen) continue;
      sleeping_.fetch_add(1, std::memory_order_seq_cst);
      epoch_.wait(seen, std::memory_order_seq_cst);
      sleeping_.fetch_sub(1, std::memory_order_seq_cst);
    }
  }

  std::mutex lock_;
  std::vector<std::thread> workers_;
  Job* head_ = nullptr;
  int idle_ = 0;  // guarded by lock_
  std::atomic<u32> epoch_{0};
  std::atomic<int> sleeping_{0};
};

// body(begin, end, slot) over [0, n) in fixed pieces of `grain`.
template <class F>
void parallel_for(i64 n, i64 grain, int threads, F&& body) {
  if (n <= 0) return;
  grain = std::max<i64>(1, grain);
  const i64 chunks = (n + grain - 1) / grain;
  Pool::instance().run(chunks, threads, [&](i64 c, int s) { body(c * grain, std::min(n, (c + 1) * grain), s); });
}

// Deterministic sum of f(begin, end) over fixed blocks.
template <class F>
double parallel_sum(i64 n, i64 grain, int threads, F&& f) {
  if (n <= 0) return 0.0;
  const i64 chunks = (n + grain - 1) / grain;
  if (chunks == 1) return f(i64{0}, n);
  double small[64];
  std::vector<double> large;
  double* part = small;
  if (chunks > 64) {
    large.resize(static_cast<std::size_t>(chunks));
    part = large.data();
  }
  Pool::instance().run(chunks, threads, [&](i64 c, int) { part[c] = f(c * grain, std::min(n, (c + 1) * grain)); });
  double total = 0.0;
  for (i64 c = 0; c < chunks; ++c) total += part[c];
  return total;
}

inline int threads_for(i64 work, i64 per_thread, int threads) {
  return static_cast<int>(std::max<i64>(1, std::min<i64>(threads, work / std::max<i64>(1, per_thread))));
}

// f(task, slot, team) for every task, the largest first. A task gets threads in
// proportion to its part of all the work, at most one per `grain` of its own.
// Tasks with several go side by side as long as their teams fit; the others
// follow, one thread each.
template <class F>
void deal(const std::vector<i64>& work, i64 grain, int threads, F&& f) {
  std::vector<i64> order(work.size());
  std::iota(order.begin(), order.end(), i64{0});
  std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return work[static_cast<std::size_t>(a)] > work[static_cast<std::size_t>(b)]; });
  const i64 fair = std::max(grain, std::accumulate(work.begin(), work.end(), i64{0}) / std::max(1, threads));
  auto team = [&](std::size_t t) { return threads_for(work[static_cast<std::size_t>(order[t])], fair, threads); };
  std::size_t wide = 0, lanes = 0;
  for (int used = 0; wide < order.size() && team(wide) > 1; ++wide) {
    used += team(wide);
    lanes += used <= threads;
  }
  Pool::instance().run(static_cast<i64>(wide), static_cast<int>(std::max<std::size_t>(1, lanes)),
                       [&](i64 t, int slot) { f(order[static_cast<std::size_t>(t)], slot, team(static_cast<std::size_t>(t))); });
  Pool::instance().run(static_cast<i64>(order.size() - wide), threads,
                       [&](i64 t, int slot) { f(order[wide + static_cast<std::size_t>(t)], slot, 1); });
}

// Rows of one member of a team: whole blocks, shared out by load. `load` holds
// the running total of work before each block.
inline std::pair<i64, i64> share(const std::vector<i64>& load, int rank, int size) {
  auto cut = [&](int q) -> i64 {
    if (q == 0) return 0;
    if (q == size) return static_cast<i64>(load.size()) - 1;
    return std::lower_bound(load.begin(), load.end(), load.back() * q / size) - load.begin();
  };
  return {cut(rank), cut(rank + 1)};
}

// Ascending order of n values; equal values keep their order. `from` receives
// (key, index) pairs, `to` is scratch of the same length.
inline void sort_values(const double* value, i64 n, std::pair<u64, i32>*& from, std::pair<u64, i32>*& to) {
  for (i64 t = 0; t < n; ++t) {
    const double v = value[t] + 0.0;  // one zero
    u64 bits;
    std::memcpy(&bits, &v, 8);
    from[t] = {bits >> 63 ? ~bits : bits | (u64{1} << 63), static_cast<i32>(t)};
  }
  if (n < 2048) {
    std::sort(from, from + n);
    return;
  }
  for (int shift = 0; shift < 64; shift += 11) {
    i64 count[2049] = {};
    for (i64 t = 0; t < n; ++t) ++count[((from[t].first >> shift) & 2047) + 1];
    if (*std::max_element(count + 1, count + 2049) == n) continue;
    for (int d = 0; d < 2048; ++d) count[d + 1] += count[d];
    for (i64 t = 0; t < n; ++t) to[count[(from[t].first >> shift) & 2047]++] = from[t];
    std::swap(from, to);
  }
}

// ----------------------------------------------------------------- vectors
#if defined(__AVX512F__)
constexpr int kLanes = 16;
#elif defined(__AVX2__)
constexpr int kLanes = 8;
#else
constexpr int kLanes = 4;
#endif
// Values have their natural alignment. Memory is reached only through the types
// ending in u, which may sit anywhere; an attribute that lowers the alignment of
// a value would be lost wherever the type names a template.
typedef float vfloat __attribute__((vector_size(kLanes * 4)));
typedef float vfloatu __attribute__((vector_size(kLanes * 4), aligned(4), may_alias));
typedef double vdouble8 __attribute__((vector_size(64)));
typedef double vdouble8u __attribute__((vector_size(64), aligned(8), may_alias));
#if defined(__AVX512F__)
constexpr int kNative = 8;
#elif defined(__AVX2__)
constexpr int kNative = 4;
#else
constexpr int kNative = 2;
#endif
typedef double vdouble __attribute__((vector_size(kNative * 8)));
typedef double vdoubleu __attribute__((vector_size(kNative * 8), aligned(8), may_alias));
static_assert(alignof(vfloat) == sizeof(vfloat) && alignof(vdouble) == sizeof(vdouble));

inline vdouble vsplat(double v) {
#if defined(__AVX512F__)
  return (vdouble)_mm512_set1_pd(v);
#elif defined(__AVX2__)
  return (vdouble)_mm256_set1_pd(v);
#else
  return vdouble{v, v};
#endif
}
// a * b + c rounded once. Every processor we build for has the unit, so the
// bits do not depend on the machine.
inline vdouble vfused(vdouble a, vdouble b, vdouble c) {
#if defined(__AVX512F__)
  return (vdouble)_mm512_fmadd_pd((__m512d)a, (__m512d)b, (__m512d)c);
#elif defined(__AVX2__) && defined(__FMA__)
  return (vdouble)_mm256_fmadd_pd((__m256d)a, (__m256d)b, (__m256d)c);
#elif defined(__aarch64__) && defined(FISSURE_FMA)
  return FISSURE_FMA(a, b, c);
#else
  return vdouble{std::fma(a[0], b[0], c[0]), std::fma(a[1], b[1], c[1])};
#endif
}

inline vfloat vload(const float* p) { return *reinterpret_cast<const vfloatu*>(p); }
inline void vstore(float* p, vfloat v) { *reinterpret_cast<vfloatu*>(p) = v; }
inline vfloat vset(float v) {
#if defined(__AVX512F__)
  return (vfloat)_mm512_set1_ps(v);
#elif defined(__AVX2__)
  return (vfloat)_mm256_set1_ps(v);
#else
  return vfloat{v, v, v, v};
#endif
}
inline vfloat vfma(vfloat a, vfloat b, vfloat c) {  // a * b + c, only inside filters
#if defined(__AVX512F__)
  return (vfloat)_mm512_fmadd_ps((__m512)a, (__m512)b, (__m512)c);
#elif defined(__AVX2__) && defined(__FMA__)
  return (vfloat)_mm256_fmadd_ps((__m256)a, (__m256)b, (__m256)c);
#elif defined(__aarch64__) && defined(FISSURE_FMA)
  return FISSURE_FMA(a, b, c);
#else
  return a * b + c;
#endif
}
inline vfloat vmax(vfloat a, vfloat b) {
#if defined(__AVX512F__)
  return (vfloat)_mm512_max_ps((__m512)a, (__m512)b);
#elif defined(__AVX2__)
  return (vfloat)_mm256_max_ps((__m256)a, (__m256)b);
#elif defined(__SSE2__)
  return (vfloat)_mm_max_ps((__m128)a, (__m128)b);
#else
  return a > b ? a : b;
#endif
}
inline u32 vmask_ge(vfloat a, vfloat b) {
#if defined(__AVX512F__)
  return static_cast<u32>(_mm512_cmp_ps_mask((__m512)a, (__m512)b, _CMP_GE_OQ));
#elif defined(__AVX2__)
  return static_cast<u32>(_mm256_movemask_ps(_mm256_cmp_ps((__m256)a, (__m256)b, _CMP_GE_OQ)));
#elif defined(__SSE2__)
  return static_cast<u32>(_mm_movemask_ps(_mm_cmpge_ps((__m128)a, (__m128)b)));
#else
  auto m = a >= b;
  u32 r = 0;
  for (int i = 0; i < kLanes; ++i) r |= static_cast<u32>(m[i] & 1) << i;
  return r;
#endif
}

// Fixed eight-lane accumulation: the same bits at every vector width.
inline double sum8(const vdouble8& v) {
  return ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
}
inline double dot(const double* a, const double* b, i64 n) {
  vdouble8 acc{};
  i64 i = 0;
  for (; i + 8 <= n; i += 8) acc += *reinterpret_cast<const vdouble8u*>(a + i) * *reinterpret_cast<const vdouble8u*>(b + i);
  double s = sum8(acc);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}
inline double squared_norm(const double* a, i64 n) { return dot(a, a, n); }

inline double maximum(const double* x, i64 n) {
  double top = -kInf;
  i64 p = 0;
  if (n >= 8) {
    vdouble8 v = *reinterpret_cast<const vdouble8u*>(x);
    for (p = 8; p + 8 <= n; p += 8) {
      const vdouble8u& u = *reinterpret_cast<const vdouble8u*>(x + p);
      v = u > v ? u : v;
    }
    for (int k = 0; k < 8; ++k) top = std::max(top, v[k]);
  }
  for (; p < n; ++p) top = std::max(top, x[p]);
  return top;
}

// sum_p w[p] x[col[p]] in the same eight lanes.
inline double gather_dot(const double* w, const u16* col, const double* x, i64 n) {
  vdouble8 acc{};
  i64 p = 0;
  for (; p + 8 <= n; p += 8) {
    const vdouble8 v = {x[col[p]],     x[col[p + 1]], x[col[p + 2]], x[col[p + 3]],
                        x[col[p + 4]], x[col[p + 5]], x[col[p + 6]], x[col[p + 7]]};
    acc += *reinterpret_cast<const vdouble8u*>(w + p) * v;
  }
  double s = sum8(acc);
  for (; p < n; ++p) s += w[p] * x[col[p]];
  return s;
}

}  // namespace fissure
