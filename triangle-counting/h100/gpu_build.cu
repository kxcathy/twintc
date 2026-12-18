// Device-side contraction (12/03): build the weighted consecutive-twin quotient on the GPU from an
// uploaded scalar CSR, then count on it.
//
// Runs are maximal intervals of consecutive true twins (no tile cut is needed on the device):
//   heads   : head[u] = 1 unless u-1 and u are twins (same test as the host builder)
//   run ids : inclusive scan of head; run[x] = scan[x] - 1; rep[a] = first vertex of run a
//   forward : in the sorted row of rep[a], the entries after a's own block that are heads are
//             exactly the representatives of a's forward runs (each run is a contiguous block that
//             starts at its head), so the quotient row is the head-filtered row mapped to run ids
//   count   : the weighted forward kernel of hybrid/device.cu (same code, q read from device
//             memory) plus sum_a C(w,3) + C(w,2)(d+1-w), reduced on the device
// One allocation sized for the worst case (q <= n, e <= arcs), as the raw GPU route does, and no
// host round trip until the final 32-byte readback: q and e stay on the device and later kernels
// read them there. Charged to the query: upload, build, count plus readback, and the free.
#include "../novelty/frontier/hybrid/api.hpp"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace gpubuild {
using U64 = unsigned long long;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static void ck(cudaError_t s) { if (s != cudaSuccess) throw std::runtime_error(std::string("gpu_build: ") + cudaGetErrorString(s)); }

__device__ __forceinline__ int lower_dev(const int* col, int l, int r, int key) {
  while (l < r) { int m = l + (r - l) / 2; if (col[m] < key) l = m + 1; else r = m; }
  return l;
}

// head[b] = 0 iff b-1 and b are true twins: equal degree and rows that differ only where
// b-1's row holds b and b's row holds b-1. One warp per vertex, lanes compare the rows.
__global__ void heads_k(int n, const int* off, const int* col, int* head) {
  const int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (b >= n) return;
  int twin = 0;
  if (b > 0) {
    const int a = b - 1, lo = off[a], hi = off[b], next = off[b + 1], d = hi - lo;
    if (d > 0 && next - hi == d) {
      const int k = lower_dev(col, lo, hi, b) - lo;  // position of b in a's row
      if (k < d && col[lo + k] == b && col[hi + k] == a) {
        int bad = 0;
        for (int j = lane; j < d && !bad; j += 32) bad = (j != k && col[lo + j] != col[hi + j]);
        twin = !__any_sync(0xffffffffu, bad);
      }
    }
  }
  if (lane == 0) head[b] = !twin;
}

__global__ void reps_k(int n, const int* head, const int* incl, int* rep) {
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u < n && head[u]) rep[incl[u] - 1] = u;
}

// One warp per run (grid sized for n, runs beyond q = incl[n-1] exit): forward start, number of
// forward runs, width, and the run's correction.
__global__ void count_k(int n, const int* qp, const int* off, const int* col, const int* head, const int* rep,
                        int* start, int* cnt, int* width, U64* corr) {
  const int lane = threadIdx.x % 32, q = *qp, warps = gridDim.x * blockDim.x / 32;
  U64 local = 0;
  for (int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32; a < q; a += warps) {
    const int u = rep[a], w = (a + 1 < q ? rep[a + 1] : n) - u, end = off[u + 1];
    const int s = lower_dev(col, off[u], end, u + w);
    int c = 0;
    for (int i = s + lane; i < end; i += 32) c += head[col[i]];
    for (int d = 16; d; d /= 2) c += __shfl_down_sync(0xffffffffu, c, d);
    if (lane == 0) {
      start[a] = s; cnt[a] = c; width[a] = w;
      const U64 W = U64(w), deg = U64(end - off[u]);
      local += (W >= 3 ? W * (W - 1) * (W - 2) / 6 : 0) + W * (W - 1) / 2 * (deg + 1 - W);
    }
  }
  if (lane == 0 && local) atomicAdd(corr, local);
}

__global__ void emit_k(const int* qp, const int* off, const int* col, const int* head, const int* incl,
                       const int* rep, const int* start, const int* offq, int* dst) {
  const int lane = threadIdx.x % 32, q = *qp, warps = gridDim.x * blockDim.x / 32;
  for (int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32; a < q; a += warps) {
    const int end = off[rep[a] + 1];
    int base = offq[a];
    for (int i0 = start[a]; i0 < end; i0 += 32) {
      const int i = i0 + lane;
      const int x = i < end ? col[i] : 0;
      const bool f = i < end && head[x];
      const unsigned m = __ballot_sync(0xffffffffu, f);
      if (f) dst[base + __popc(m & ((1u << lane) - 1))] = incl[x] - 1;
      base += __popc(m);
    }
  }
}

// weighted_forward<false> of hybrid/device.cu with q read from device memory.
__global__ void weighted_k(const int* qp, const int* off, const int* weights, const int* dst, U64* total) {
  const int lane = threadIdx.x % 32, q = *qp, warps = gridDim.x * blockDim.x / 32;
  U64 ans = 0;
  for (int u = (blockIdx.x * blockDim.x + threadIdx.x) / 32; u < q; u += warps) {
    const int end = off[u + 1];
    U64 mine = 0;
    for (int i = off[u] + lane; i + 1 < end; i += 32) {
      const int v = dst[i]; int a = i + 1, b = off[v], last = off[v + 1];
      U64 common = 0;
      while (a < end && b < last) {
        const int x = dst[a], y = dst[b];
        if (x == y) common += weights[x];
        a += x <= y; b += y <= x;
      }
      mine += U64(weights[v]) * common;
    }
    ans += mine * weights[u];
  }
  for (int d = 16; d; d /= 2) ans += __shfl_down_sync(0xffffffffu, ans, d);
  __shared__ U64 sums[8];
  if (!lane) sums[threadIdx.x / 32] = ans;
  __syncthreads();
  if (!threadIdx.x) { U64 s = 0; for (int i = 0; i < 8; ++i) s += sums[i]; if (s) atomicAdd(total, s); }
}

__global__ void tail_k(int n, const int* incl, const int* offq, U64* out) {  // q and e for the report
  out[2] = U64(incl[n - 1]); out[3] = U64(offq[incl[n - 1]]);
}

// TC_GB_PROFILE=1 prints per-step device times (CUDA events) to stderr; for tuning only.
static const bool profile = [] { const char* e = std::getenv("TC_GB_PROFILE"); return e && *e == '1'; }();
struct Marks {
  cudaEvent_t ev[8]; int k = 0; cudaStream_t st;
  explicit Marks(cudaStream_t s) : st(s) { if (profile) for (auto& e : ev) cudaEventCreate(&e); }
  void mark() { if (profile && k < 8) cudaEventRecord(ev[k++], st); }
  void dump(const char* names) {
    if (!profile) return;
    cudaEventSynchronize(ev[k - 1]);
    std::fprintf(stderr, "gpu_build %s:", names);
    for (int i = 1; i < k; ++i) { float ms; cudaEventElapsedTime(&ms, ev[i - 1], ev[i]); std::fprintf(stderr, " %.3f", ms); }
    std::fprintf(stderr, "\n");
    for (auto& e : ev) cudaEventDestroy(e);
  }
};

static size_t up(size_t b) { return (b + 255) & ~size_t(255); }

U64 count(const int* off_h, int n, const int* col_h, long arcs, Phases& ph) {
  if (arcs == 0) return 0;
  cudaStream_t st = cudaStreamLegacy;
  Marks mk(st);
  // Worst-case layout in one allocation.
  size_t scan_bytes = 0, s2 = 0;
  ck(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, (int*)nullptr, (int*)nullptr, n, st));
  ck(cub::DeviceScan::ExclusiveSum(nullptr, s2, (int*)nullptr, (int*)nullptr, n + 1, st));
  scan_bytes = std::max(scan_bytes, s2);
  const size_t N1 = size_t(n) + 1, A = size_t(arcs);
  size_t at = 0;
  auto slot = [&](size_t bytes) { size_t o = at; at += up(bytes); return o; };
  const size_t o_off = slot(N1 * 4), o_col = slot(A * 4), o_head = slot(N1 * 4), o_incl = slot(N1 * 4),
               o_rep = slot(N1 * 4), o_start = slot(N1 * 4), o_cnt = slot(N1 * 4), o_width = slot(N1 * 4),
               o_offq = slot(N1 * 4), o_dst = slot(A * 4), o_sums = slot(4 * sizeof(U64)), o_tmp = slot(scan_bytes);
  auto t = Clock::now();
  char* base = nullptr;
  ck(cudaMalloc(&base, at));
  int *off = (int*)(base + o_off), *col = (int*)(base + o_col), *head = (int*)(base + o_head), *incl = (int*)(base + o_incl),
      *rep = (int*)(base + o_rep), *start = (int*)(base + o_start), *cnt = (int*)(base + o_cnt), *width = (int*)(base + o_width),
      *offq = (int*)(base + o_offq), *dst = (int*)(base + o_dst);
  U64* sums = (U64*)(base + o_sums);  // [0] correction, [1] weighted count, [2] q, [3] e
  void* tmp = base + o_tmp;
  ck(cudaMemcpy(off, off_h, N1 * 4, cudaMemcpyHostToDevice));
  ck(cudaMemcpy(col, col_h, A * 4, cudaMemcpyHostToDevice));
  ph.upload_ms = since(t); ph.transfer_bytes = (N1 + A) * 4;

  t = Clock::now();
  mk.mark();
  ck(cudaMemsetAsync(sums, 0, 4 * sizeof(U64), st));
  ck(cudaMemsetAsync(cnt, 0, N1 * 4, st));
  heads_k<<<(size_t(n) * 32 + 255) / 256, 256, 0, st>>>(n, off, col, head); ck(cudaGetLastError());
  mk.mark();
  ck(cub::DeviceScan::InclusiveSum(tmp, scan_bytes, head, incl, n, st));
  reps_k<<<(n + 255) / 256, 256, 0, st>>>(n, head, incl, rep); ck(cudaGetLastError());
  const int* qp = incl + n - 1;
  int sms = 0; ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const unsigned grid = unsigned(std::min<size_t>((size_t(n) * 32 + 255) / 256, size_t(sms) * 32));  // grid-stride over runs
  mk.mark();
  count_k<<<grid, 256, 0, st>>>(n, qp, off, col, head, rep, start, cnt, width, sums); ck(cudaGetLastError());
  mk.mark();
  ck(cub::DeviceScan::ExclusiveSum(tmp, scan_bytes, cnt, offq, n + 1, st));
  emit_k<<<grid, 256, 0, st>>>(qp, off, col, head, incl, rep, start, offq, dst); ck(cudaGetLastError());
  mk.mark();
  ck(cudaStreamSynchronize(st));
  ph.build_ms = since(t);

  t = Clock::now();
  weighted_k<<<grid, 256, 0, st>>>(qp, offq, width, dst, sums + 1); ck(cudaGetLastError());
  tail_k<<<1, 1, 0, st>>>(n, incl, offq, sums); ck(cudaGetLastError());
  mk.mark();
  mk.dump("heads | scan+reps | count | scan+emit | weighted");
  U64 h[4];
  ck(cudaMemcpy(h, sums, sizeof(h), cudaMemcpyDeviceToHost));
  ph.kernel_return_ms = since(t);
  ph.classes = int(h[2]); ph.forward_edges = int(h[3]);

  t = Clock::now();
  ck(cudaFree(base));
  ph.cleanup_ms = since(t);
  return h[0] + h[1];
}
}  // namespace gpubuild

unsigned long long gpu_build_count(const int* off, int n, const int* col, long arcs, Phases& ph) {
  return gpubuild::count(off, n, col, arcs, ph);
}
