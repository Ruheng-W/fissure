// Row access. A Source names rows of the caller's matrix; none is copied.
// Statistics see binary64 rows ((raw - origin) / unit - mean), computed as they
// are read. Distances are taken on the raw values.
#pragma once
#include "base.hpp"

namespace fissure {

enum Dtype : i32 { kF32 = 0, kF64, kI8, kU8, kI16, kU16, kI32, kU32, kI64, kU64 };

// Marks an index into the source's own table instead of the caller's matrix.
constexpr u32 kOwn = u32{1} << 31;

struct Source {
  // Dense: data + strides in bytes. Compressed rows: ptr / col / data.
  const void* data;
  i64 n, d;
  i64 row_stride, col_stride;
  const i64* ptr;   // null when dense
  const i32* col;
  const u32* index;  // rows of the matrix that belong to this source, or null
  const double* table;  // further rows in binary64, side by side, or null
  const double* origin;
  const double* mean;
  double unit;
  i32 dtype;
  i32 device;  // whether searches may use a CUDA device
  const u32* columns;  // the d columns of the matrix that belong to it, ascending, or null
};

template <class T>
inline void load_dense(const Source& s, i64 i, double* out) {
  const char* base = static_cast<const char*>(s.data) + i * s.row_stride;
  if (s.columns) {
    for (i64 k = 0; k < s.d; ++k) out[k] = static_cast<double>(*reinterpret_cast<const T*>(base + s.columns[k] * s.col_stride));
  } else if (s.col_stride == static_cast<i64>(sizeof(T))) {
    const T* x = reinterpret_cast<const T*>(base);
    for (i64 k = 0; k < s.d; ++k) out[k] = static_cast<double>(x[k]);
  } else {
    for (i64 k = 0; k < s.d; ++k) out[k] = static_cast<double>(*reinterpret_cast<const T*>(base + k * s.col_stride));
  }
}

template <class T>
inline void load_sparse(const Source& s, i64 i, double* out) {
  std::fill(out, out + s.d, 0.0);
  const T* x = static_cast<const T*>(s.data);
  for (i64 p = s.ptr[i]; p < s.ptr[i + 1]; ++p) {
    i64 k = s.col[p];
    if (s.columns) {
      const u32* at = std::lower_bound(s.columns, s.columns + s.d, static_cast<u32>(k));
      if (at == s.columns + s.d || *at != static_cast<u32>(k)) continue;
      k = at - s.columns;
    }
    out[k] += static_cast<double>(x[p]);
  }
}

inline void load_raw(const Source& s, i64 i, double* out) {
  if (s.index) i = s.index[i];
  if (i & kOwn) {
    std::copy_n(s.table + (i ^ kOwn) * s.d, s.d, out);
    return;
  }
#define FISSURE_CASE(code, type) \
  case code:                     \
    return s.ptr ? load_sparse<type>(s, i, out) : load_dense<type>(s, i, out)
  switch (s.dtype) {
    FISSURE_CASE(kF32, float);
    FISSURE_CASE(kF64, double);
    FISSURE_CASE(kI8, std::int8_t);
    FISSURE_CASE(kU8, std::uint8_t);
    FISSURE_CASE(kI16, std::int16_t);
    FISSURE_CASE(kU16, std::uint16_t);
    FISSURE_CASE(kI32, std::int32_t);
    FISSURE_CASE(kU32, std::uint32_t);
    FISSURE_CASE(kI64, std::int64_t);
    FISSURE_CASE(kU64, std::uint64_t);
  }
#undef FISSURE_CASE
}

inline void load_normalized(const Source& s, i64 i, double* out) {
  load_raw(s, i, out);
  const double unit = s.unit;
  for (i64 k = 0; k < s.d; ++k) out[k] = (out[k] - s.origin[k]) / unit - s.mean[k];
}

// Rows that lie anywhere in memory are asked for a batch at a time and read
// once they are on their way: the waits overlap.
constexpr i64 kBatch = 64;

// at[t] = table[at[t]]; without a table they stay.
inline void follow(const u32* table, i64* at, i64 count) {
  if (!table) return;
  for (i64 t = 0; t < count; ++t) __builtin_prefetch(table + at[t]);
  for (i64 t = 0; t < count; ++t) at[t] = table[at[t]];
}

// Ask for the first lines of a dense row; the processor fetches the others.
inline void ask(const Source& s, i64 i) {
  if (s.index) i = s.index[i];
  const bool own = i & kOwn;
  const char* row = own ? reinterpret_cast<const char*>(s.table + (i ^ kOwn) * s.d) : static_cast<const char*>(s.data) + i * s.row_stride;
  const i64 bytes = std::min<i64>(s.d * (own ? i64{8} : s.col_stride), 512);
  for (i64 b = 0; b < bytes; b += 64) __builtin_prefetch(row + b);
}

// Rows at[0], ... of a source, at most a batch, normalized.
inline void load_batch(const Source& s, i64* at, i64 count, double* out) {
  follow(s.index, at, count);
  Source direct = s;
  direct.index = nullptr;
  if (!s.ptr) {
    for (i64 t = 0; t < count; ++t) ask(direct, at[t]);
  }
  for (i64 t = 0; t < count; ++t) load_normalized(direct, at[t], out + t * s.d);
}

// The same for any number of rows id(0), id(1), ...
template <class Id>
void load_rows(const Source& s, i64 count, Id&& id, double* out) {
  i64 at[kBatch];
  for (i64 a = 0; a < count; a += kBatch) {
    const i64 have = std::min(kBatch, count - a);
    for (i64 t = 0; t < have; ++t) at[t] = static_cast<i64>(id(a + t));
    load_batch(s, at, have, out + a * s.d);
  }
}

// Some rows of a source as a source of their own; `place` holds the index.
template <class Rows>
Source select(const Source& s, i64 count, Rows&& row, std::vector<u32>& place) {
  place.resize(static_cast<std::size_t>(count));
  for (i64 i = 0; i < count; ++i) {
    const i64 r = static_cast<i64>(row(i));
    place[static_cast<std::size_t>(i)] = s.index ? s.index[r] : static_cast<u32>(r);
  }
  Source out = s;
  out.n = count;
  out.index = place.data();
  return out;
}

namespace detail {
// |(x - y) * inverse|^2 in sixteen lanes, added in a fixed order with fused
// steps: the bits are the same for every vector width.
template <class T>
inline double gap(const double* x, const T* y, i64 d, double inverse) {
  constexpr int kParts = 16 / kNative;
  typedef T Narrow __attribute__((vector_size(kNative * sizeof(T)), aligned(alignof(T)), may_alias));
  vdouble s[kParts] = {};
  const vdouble unit = vsplat(inverse);
  auto step = [&](const double* a, const T* b) {
#pragma GCC unroll 8
    for (int p = 0; p < kParts; ++p) {
      const vdouble wide = __builtin_convertvector(*reinterpret_cast<const Narrow*>(b + p * kNative), vdouble);
      const vdouble t = (*reinterpret_cast<const vdoubleu*>(a + p * kNative) - wide) * unit;
      s[p] = vfused(t, t, s[p]);
    }
  };
  i64 h = 0;
  for (; h + 16 <= d; h += 16) step(x + h, y + h);
  if (h < d) {
    double a[16] = {};
    T b[16] = {};
    std::copy(x + h, x + d, a);
    std::copy(y + h, y + d, b);
    step(a, b);
  }
  double lane[16];
  std::memcpy(lane, s, sizeof(lane));
  for (int width = 8; width; width /= 2) {
    for (int c = 0; c < width; ++c) lane[c] += lane[c + width];
  }
  return lane[0];
}
}  // namespace detail

// Squared distances from one row of a source to rows of another that shares its
// location and unit. Raw differences are exact or nearly so: steps that are
// equal in the data stay equal here.
class Gauge {
 public:
  Gauge() = default;
  Gauge(const Source& from, const Source& to) : from_(&from), to_(&to), x_(static_cast<std::size_t>(from.d)) {
    // A raw difference must not overflow, nor its unit vanish.
    raw_ = from.unit > std::ldexp(1.0, -1000) && from.unit < std::ldexp(1.0, 1000);
    if (raw_) inverse_ = 1.0 / from.unit;
    if (raw_ && !to.ptr) {
      if (to.dtype == kF32 && to.col_stride == 4) kind_ = 1;
      if (to.dtype == kF64 && to.col_stride == 8) kind_ = 2;
    }
    if (!kind_) y_.resize(static_cast<std::size_t>(to.d));
  }
  // Measure from row i.
  void stand(i64 i) { raw_ ? load_raw(*from_, i, x_.data()) : load_normalized(*from_, i, x_.data()); }
  double operator()(i64 j) {
    const i64 d = to_->d, i = to_->index ? static_cast<i64>(to_->index[j]) : j;
    if (raw_ && (i & kOwn)) return detail::gap(x_.data(), to_->table + (i ^ kOwn) * d, d, inverse_);
    const char* row = static_cast<const char*>(to_->data) + i * to_->row_stride;
    if (kind_ == 1) return detail::gap(x_.data(), reinterpret_cast<const float*>(row), d, inverse_);
    if (kind_ == 2) return detail::gap(x_.data(), reinterpret_cast<const double*>(row), d, inverse_);
    raw_ ? load_raw(*to_, j, y_.data()) : load_normalized(*to_, j, y_.data());
    return detail::gap(x_.data(), y_.data(), d, inverse_);
  }
  // Ask for row j, or for row i to stand on, ahead of its turn.
  void expect(i64 j) const {
    if (kind_) ask(*to_, j);
  }
  void await(i64 i) const {
    if (!from_->ptr) ask(*from_, i);
  }

 private:
  const Source* from_ = nullptr;
  const Source* to_ = nullptr;
  std::vector<double> x_, y_;
  double inverse_ = 1.0;
  bool raw_ = true;
  int kind_ = 0;  // 1, 2: packed binary32 or binary64 rows
};

}  // namespace fissure
