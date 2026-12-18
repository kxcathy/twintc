#pragma once
// Latency-free emit for the weighted true-twin quotient (build-cost study, 2026-12-01).
//
// Produces exactly hybrid::pack's payload (q+1 forward offsets, q widths, destinations;
// same class numbering and order), so every existing kernel consumes it unchanged.
//
// hybrid::pack emits a representative's forward row by hopping over each destination
// class (p += width[*p]); every step waits on two dependent loads. Here certification
// also labels every vertex with its tile-local class rank, and emit scans the forward
// row linearly: the class of x is base[x / tile] + rank[x], and a class's members are
// consecutive IDs that appear as one contiguous block in any row that touches them,
// so dropping repeats of the previous class yields the same destination list. The
// loads are independent and the dedupe is branch-free. Each tile writes into its own
// buffer sized by its forward-entry bound, so no vector reallocates.
#include "../novelty/frontier/hybrid/builder.hpp"
#include <cstdlib>
#include <omp.h>

namespace fastpack {
// Phase timestamps of the last pack() call (ms), for the build profile only.
inline double phase_ms[4];
inline double stamp() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
struct Tile {
  int groups = 0, base = 0, bound = 0, edges = 0, edge_offset = 0;
  U64 correction = 0;
  std::unique_ptr<int[]> dst;
  int* buf = nullptr;  // this tile's emit buffer (its own allocation, or a slice of the arena)
  long arena_at = 0;
};

// Builder variants for the certification study (bitmask; env TC_FASTPACK; 0 = the 12/01 builder).
// Every variant produces the identical payload.
//   1: dynamic tile schedule in certification (tiles differ in edge count)
//   2: single-pass vector twin test (AVX-512 when compiled for it) instead of hybrid::twins
//   4: one arena for all per-tile emit buffers instead of one allocation per tile
inline int variant = [] { const char* e = std::getenv("TC_FASTPACK"); return e ? std::atoi(e) : 0; }();

// Same predicate as hybrid::twins: the sorted open rows of a and a+1 have equal length and
// differ in exactly one slot, which holds a+1 in a's row and a in a+1's row. One pass, one
// branch per vector, no library call; rejects as soon as a second mismatch appears.
inline bool twins_vec(const Input& g, int a) {
  const int lo = g.offset[a], mid = g.offset[a + 1], d = mid - lo;
  if (!d || g.offset[a + 2] - mid != d) return false;
  const int *x = g.columns.data() + lo, *y = g.columns.data() + mid;
  if ((x[0] != y[0] && (x[0] != a + 1 || y[0] != a)) ||
      (x[d - 1] != y[d - 1] && (x[d - 1] != a + 1 || y[d - 1] != a))) return false;
  int pos = -1, i = 0;
#if defined(__AVX512F__)
  for (; i + 16 <= d; i += 16) {
    const unsigned m = _mm512_cmpneq_epi32_mask(_mm512_loadu_si512(x + i), _mm512_loadu_si512(y + i));
    if (m) { if (pos >= 0 || (m & (m - 1))) return false; pos = i + __builtin_ctz(m); }
  }
#else
  for (; i + 8 <= d; i += 8) {
    const __m256i xx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
    const __m256i yy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
    const unsigned m = ~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(xx, yy)))) & 255u;
    if (m) { if (pos >= 0 || (m & (m - 1))) return false; pos = i + __builtin_ctz(m); }
  }
#endif
  for (; i < d; ++i)
    if (x[i] != y[i]) { if (pos >= 0) return false; pos = i; }
  return pos >= 0 && x[pos] == a + 1 && y[pos] == a;
}
// Representatives fetched ahead in emit (TC_PREFETCH overrides, for tuning only).
inline const int prefetch_heads = [] { const char* e = std::getenv("TC_PREFETCH"); return e ? std::atoi(e) : 8; }();

inline hybrid::Packed pack(const Input& g) {
  constexpr unsigned tile = hybrid::tile_size;
  const int n = int(g.offset.size()) - 1, tiles = int((unsigned(n) + tile - 1) / tile);
  // rank: tile-local class of every vertex; head: tile t lists its representatives
  // from index t*tile on; start: first forward entry of each representative's row.
  std::unique_ptr<int[]> rank(new int[n]), head(new int[n]), start(new int[n]);
  std::vector<Tile> parts(tiles);
  const int* col = g.columns.data();
  hybrid::Packed out;
  const int fv = variant;
  const bool vec = fv & 2;
  std::unique_ptr<int[]> arena;
  omp_set_schedule(fv & 1 ? omp_sched_dynamic : omp_sched_static, fv & 1 ? 4 : 0);
  phase_ms[0] = stamp();
  #pragma omp parallel
  {
    // Certification: runs of consecutive true twins inside a tile.
    #pragma omp for schedule(runtime)
    for (int t = 0; t < tiles; ++t) {
      const int first = int(t * tile), end = std::min(n, first + int(tile));
      auto& part = parts[t];
      for (int u = first; u < end;) {
        int z = u + 1;
        while (z < end && (vec ? twins_vec(g, z - 1) : hybrid::twins(g, z - 1))) ++z;
        const int w = z - u, r = part.groups++;
        for (int x = u; x < z; ++x) rank[x] = r;
        head[first + r] = u;
        const int s = int(std::lower_bound(col + g.offset[u], col + g.offset[u + 1], z) - col);
        start[u] = s;
        part.bound += g.offset[u + 1] - s;
        part.correction += choose3(U64(w)) + choose2(U64(w)) * (degree(g, u) + 1 - w);
        u = z;
      }
    }
    #pragma omp single
    phase_ms[1] = stamp();
    #pragma omp single
    {
      long total = 0;
      for (auto& part : parts) {
        part.base = out.groups; out.groups += part.groups; out.correction += part.correction;
        part.arena_at = total; total += std::max(1, part.bound);
      }
      if (fv & 4) arena.reset(new int[total]);
    }
    // Emit: linear scan of each representative's forward row; map to classes and drop
    // repeats of the previous class. Representative rows are scattered after the
    // certification pass has streamed past them, so prefetch a few rows ahead.
    #pragma omp for schedule(dynamic, 4)
    for (int t = 0; t < tiles; ++t) {
      const int first = int(t * tile);
      auto& part = parts[t];
      if (fv & 4) part.buf = arena.get() + part.arena_at;
      else { part.dst.reset(new int[std::max(1, part.bound)]); part.buf = part.dst.get(); }
      int* dst = part.buf;
      const int* heads = head.get() + first;
      for (int k = 0; k < std::min(prefetch_heads, part.groups); ++k) __builtin_prefetch(col + start[heads[k]]);
      int count = 0;
      for (int k = 0; k < part.groups; ++k) {
        if (k + prefetch_heads < part.groups) {
          const int v = heads[k + prefetch_heads];
          __builtin_prefetch(col + start[v]);
          __builtin_prefetch(col + start[v] + 16);
        }
        const int u = heads[k], s = start[u], stop = g.offset[u + 1];
        start[u] = count;  // reuse as the local row offset
        int prev = -1;
        for (int i = s; i < stop; ++i) {
          const unsigned x = unsigned(col[i]);
          const int c = parts[x / tile].base + rank[x];
          dst[count] = c;
          count += c != prev;
          prev = c;
        }
      }
      part.edges = count;
    }
    #pragma omp single
    {
      phase_ms[2] = stamp();
      for (auto& part : parts) { part.edge_offset = out.edges; out.edges += part.edges; }
      out.data.reset(new int[2 * size_t(out.groups) + 1 + out.edges]);
      out.data[out.groups] = out.edges;
    }
    #pragma omp for schedule(static)
    for (int t = 0; t < tiles; ++t) {
      const int first = int(t * tile), end = std::min(n, first + int(tile));
      auto& part = parts[t];
      const int* heads = head.get() + first;
      for (int k = 0; k < part.groups; ++k) {
        const int u = heads[k], next = k + 1 < part.groups ? heads[k + 1] : end;
        out.data[part.base + k] = part.edge_offset + start[u];
        out.data[out.groups + 1 + part.base + k] = next - u;
      }
      std::copy(part.buf, part.buf + part.edges, out.data.get() + 2 * size_t(out.groups) + 1 + part.edge_offset);
      part.dst.reset();
    }
  }
  phase_ms[3] = stamp();
  return out;
}

// CPU finish on the same payload (identical to placement::cpu_residual).
inline U64 residual(const hybrid::Packed& p) {
  const int *row = p.data.get(), *weights = row + p.groups + 1, *dest = weights + p.groups;
  U64 count = 0;
  #pragma omp parallel reduction(+ : count)
  {
    std::vector<int> marked(p.groups, -1);
    #pragma omp for schedule(dynamic, 64)
    for (int i = 0; i < p.groups; ++i) {
      U64 local = 0;
      for (int t = row[i]; t < row[i + 1]; ++t) marked[dest[t]] = i;
      for (int t = row[i]; t + 1 < row[i + 1]; ++t) {
        int v = dest[t];
        U64 matches = 0;
        for (int k = row[v]; k < row[v + 1]; ++k)
          if (marked[dest[k]] == i) matches += weights[dest[k]];
        local += U64(weights[v]) * matches;
      }
      count += U64(weights[i]) * local;
    }
  }
  return count;
}
}  // namespace fastpack
