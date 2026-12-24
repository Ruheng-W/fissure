// Candidate neighbours on a CUDA device. Tables lie coordinate after coordinate:
// value h of row i is at h * rows + i. Row counts are padded to multiples of 256.
//
// A score is x . y - bias(y); references with the highest scores are nearest.
// Scores carry a rounding error; `margin` is twice its bound, so whatever lies
// within the margin of the k-th best score is handed back to be measured.
typedef unsigned int u32;

// Unsigned keys in ascending order, best score first.
static __device__ __forceinline__ u32 key_of(float score) {
  const u32 b = __float_as_uint(score);
  return b >> 31 ? b : ~b & 0x7fffffffu;
}
static __device__ __forceinline__ float score_of(u32 key) { return __uint_as_float(key >> 31 ? key : ~key & 0x7fffffffu); }

// Lowest score that may still belong to a reference as good as `bar`.
static __device__ __forceinline__ float least(float bar, float margin) { return bar - margin - fabsf(bar) * 2.4e-7f - 1.2e-38f; }

// One thread forms the products of 8 queries with 8 references.
struct Tile {
  float at[8][8];
  __device__ __forceinline__ Tile(const float* query, long queries, const float* ref, long refs, int d) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
#pragma unroll
      for (int r = 0; r < 8; ++r) at[q][r] = 0.0f;
    }
    for (int h = 0; h < d; ++h, query += queries, ref += refs) {
      const float4 a0 = *reinterpret_cast<const float4*>(query), a1 = *reinterpret_cast<const float4*>(query + 4);
      const float4 b0 = *reinterpret_cast<const float4*>(ref), b1 = *reinterpret_cast<const float4*>(ref + 4);
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int q = 0; q < 8; ++q) {
#pragma unroll
        for (int r = 0; r < 8; ++r) at[q][r] = fmaf(a[q], b[r], at[q][r]);
      }
    }
  }
};

// out[q * refs + r] = x_q . y_r. A block of 256 threads: 64 queries, 256 references.
extern "C" __global__ void products(const float* query, long queries, const float* ref, long refs, int d, float* out) {
  const int q0 = blockIdx.y * 64 + threadIdx.x / 32 * 8, r0 = blockIdx.x * 256 + threadIdx.x % 32 * 8;
  const Tile t(query + q0, queries, ref + r0, refs, d);
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    float4* to = reinterpret_cast<float4*>(out + (q0 + q) * refs + r0);
    to[0] = make_float4(t.at[q][0], t.at[q][1], t.at[q][2], t.at[q][3]);
    to[1] = make_float4(t.at[q][4], t.at[q][5], t.at[q][6], t.at[q][7]);
  }
}

// k-th smallest of `count` keys in shared memory, eight bits at a time, by all 256 threads.
static __device__ u32 smallest(const u32* key, int count, int k, u32* tally) {
  const int me = threadIdx.x;
  u32 found = 0;
  int before = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    tally[me] = 0;
    __syncthreads();
    for (int i = me; i < count; i += 256) {
      if (shift == 24 || key[i] >> (shift + 8) == found) atomicAdd(&tally[key[i] >> shift & 255u], 1u);
    }
    __syncthreads();
    int c = 0;
    while (c < 255 && before + (int)tally[c] < k) before += tally[c++];
    found = found << 8 | (u32)c;
    __syncthreads();
  }
  return found;
}

// For every query the references that may be among its k nearest. A block of
// 256 threads serves one query. The best of each of 256 * parts disjoint sets of
// references gives a first bar: k of those bests reach it. What reaches the bar is
// listed, and the exact k-th best score of the list gives the final one.
// found[q] is the number listed; above `room` the list is incomplete.
extern "C" __global__ void candidates(const float* score, const float* bias, long refs, int n, const float* margin, int self,
                                      int k, int parts, int room, u32* id, u32* found) {
  extern __shared__ u32 pool[];
  const int q = blockIdx.x, me = threadIdx.x, own = self < 0 ? -1 : self + q;
  u32 *tally = pool, *count = pool + 256, *best = pool + 258, *key = best, *which = best + room;
  score += q * refs;
  for (int p = 0; p < parts; ++p) best[p * 256 + me] = 0xffffffffu;
  for (int r = me, p = 0; r < n; r += 256, p = p + 1 == parts ? 0 : p + 1) {
    if (r == own) continue;
    const u32 v = key_of(score[r] - bias[r]);
    if (v < best[p * 256 + me]) best[p * 256 + me] = v;
  }
  __syncthreads();
  float bar = score_of(smallest(best, 256 * parts, k, tally));
  if (!me) count[0] = count[1] = 0;
  __syncthreads();
  float low = least(bar, margin[q]);
  for (int r = me; r < n; r += 256) {
    const float s = score[r] - bias[r];
    if (!(s >= low) || r == own) continue;
    const u32 at = atomicAdd(&count[0], 1u);
    if (at < (u32)room) {
      key[at] = key_of(s);
      which[at] = r;
    }
  }
  __syncthreads();
  const int listed = count[0];
  if (listed > room) {
    if (!me) found[q] = listed;
    return;
  }
  bar = score_of(smallest(key, listed, k < listed ? k : listed, tally));
  low = least(bar, margin[q]);
  for (int i = me; i < listed; i += 256) {
    if (score_of(key[i]) >= low) id[(long)q * room + atomicAdd(&count[1], 1u)] = which[i];
  }
  __syncthreads();
  if (!me) found[q] = count[1];
}

struct Closest {
  float first, second;  // the two best scores
  u32 id;               // of the best one
  __device__ __forceinline__ void meet(float score, u32 r) {
    if (score > first) {
      second = first;
      first = score;
      id = r;
    } else if (score > second) {
      second = score;
    }
  }
  __device__ __forceinline__ void meet(const Closest& o) {
    if (o.first > first) {
      second = first > o.second ? first : o.second;
      first = o.first;
      id = o.id;
    } else if (o.first > second) {
      second = o.first;
    }
  }
};

// The best reference of 64 queries among 256, one column of `part` per block.
extern "C" __global__ void closest(const float* query, long queries, const float* ref, const float* bias, long refs, int n, int d, Closest* part) {
  __shared__ Closest seen[64][32];
  const int me = threadIdx.x, q0 = me / 32 * 8, r0 = blockIdx.x * 256 + me % 32 * 8, row = blockIdx.y * 64;
  const Tile t(query + row + q0, queries, ref + r0, refs, d);
  float shift[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) shift[r] = r0 + r < n ? bias[r0 + r] : 3.4e38f;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    Closest c = {-3.4e38f, -3.4e38f, 0u};
#pragma unroll
    for (int r = 0; r < 8; ++r) c.meet(t.at[q][r] - shift[r], r0 + r);
    seen[q0 + q][me % 32] = c;
  }
  __syncthreads();
  if (me >= 64) return;
  Closest c = seen[me][0];
  for (int i = 1; i < 32; ++i) c.meet(seen[me][i]);
  part[(long)(row + me) * (refs / 256) + blockIdx.x] = c;
}

// The nearest reference of every query, or the top bit when a second one is within the margin.
extern "C" __global__ void decide(const Closest* part, int parts, int queries, const float* margin, u32* id) {
  const int q = blockIdx.x * 256 + threadIdx.x;
  if (q >= queries) return;
  Closest c = part[(long)q * parts];
  for (int p = 1; p < parts; ++p) c.meet(part[(long)q * parts + p]);
  id[q] = c.id | (c.second >= least(c.first, margin[q]) ? 0x80000000u : 0u);
}
