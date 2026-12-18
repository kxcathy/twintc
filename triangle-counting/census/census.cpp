// Applicability census: how much does true-twin contraction shrink a graph?
//
// Reads one Matrix Market file on stdin, takes the undirected off-diagonal
// pattern (A + A^T, diagonal dropped), and prints one CSV row:
//   n,m,q_consec,e_consec,q_tile,e_tile,q_global,e_global,wedge,wedge_consec
// m and e_* count undirected edges. "consec" merges maximal runs of
// consecutive IDs with identical closed neighborhoods (the paper's method);
// "tile" additionally splits runs at 1,024-ID tile boundaries, as the GPU
// builder does; "global" groups all true twins regardless of ID (an upper
// bound on what any reordering could expose). wedge = sum_u C(d(u),2) on the
// original graph; wedge_consec = sum over consecutive-run classes of
// C(dQ(v),2), an unoriented proxy for the intersection volume left after
// contraction.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;

static std::vector<char> slurp() {
  std::vector<char> buf;
  size_t cap = 1 << 24, len = 0;
  buf.resize(cap);
  for (;;) {
    size_t r = fread(buf.data() + len, 1, cap - len, stdin);
    len += r;
    if (len < cap) break;
    cap *= 2;
    buf.resize(cap);
  }
  buf.resize(len);
  buf.push_back('\0');
  return buf;
}

struct CSR {
  u32 n = 0;
  std::vector<u64> off;
  std::vector<u32> adj;
  const u32* begin(u32 u) const { return adj.data() + off[u]; }
  const u32* end(u32 u) const { return adj.data() + off[u + 1]; }
  u64 deg(u32 u) const { return off[u + 1] - off[u]; }
};

static CSR read_mm() {
  std::vector<char> buf = slurp();
  char* p = buf.data();
  if (strncmp(p, "%%MatrixMarket", 14) != 0) { fprintf(stderr, "not MM\n"); exit(2); }
  char* eol = strchr(p, '\n');
  std::string header(p, eol ? eol - p : strlen(p));
  for (auto& c : header) c = (char)tolower(c);
  if (header.find("coordinate") == std::string::npos) { fprintf(stderr, "not coordinate\n"); exit(3); }
  p = eol ? eol + 1 : p + strlen(p);
  while (*p == '%') { p = strchr(p, '\n'); if (!p) exit(4); ++p; }
  long rows = strtol(p, &p, 10), cols = strtol(p, &p, 10), nnz = strtol(p, &p, 10);
  if (rows != cols) { fprintf(stderr, "not square\n"); exit(5); }
  const bool pattern = header.find("pattern") != std::string::npos;
  std::vector<std::pair<u32, u32>> e;
  e.reserve((size_t)nnz * 2);
  for (long k = 0; k < nnz; ++k) {
    long i = strtol(p, &p, 10), j = strtol(p, &p, 10);
    // Explicitly stored zeros are not part of the sparsity pattern
    // (SuiteSparse's nnz statistic excludes them; so did the paper's inputs).
    bool zero = !pattern;
    while (*p && *p != '\n') {
      char* q = p;
      double v = strtod(p, &p);
      if (p == q) { ++p; continue; }
      if (v != 0.0) zero = false;
    }
    if (i < 1 || j < 1 || i > rows || j > rows) { fprintf(stderr, "bad entry\n"); exit(6); }
    if (i == j || zero) continue;
    e.push_back({(u32)(i - 1), (u32)(j - 1)});
    e.push_back({(u32)(j - 1), (u32)(i - 1)});
  }
  std::sort(e.begin(), e.end());
  e.erase(std::unique(e.begin(), e.end()), e.end());
  CSR g;
  g.n = (u32)rows;
  g.off.assign(g.n + 1, 0);
  g.adj.resize(e.size());
  for (auto& [a, b] : e) g.off[a + 1]++;
  for (u32 u = 0; u < g.n; ++u) g.off[u + 1] += g.off[u];
  for (size_t k = 0; k < e.size(); ++k) g.adj[k] = e[k].second;  // already row-sorted
  return g;
}

// Closed rows of u and u+1 are equal iff they are adjacent and
// N(u) \ {u+1} == N(u+1) \ {u}.
static bool consecutive_twins(const CSR& g, u32 u) {
  u32 v = u + 1;
  if (g.deg(u) != g.deg(v)) return false;
  const u32 *a = g.begin(u), *ae = g.end(u), *b = g.begin(v), *be = g.end(v);
  if (!std::binary_search(a, ae, v)) return false;
  while (a != ae || b != be) {
    if (a != ae && *a == v) { ++a; continue; }
    if (b != be && *b == u) { ++b; continue; }
    if (a == ae || b == be || *a != *b) return false;
    ++a; ++b;
  }
  return true;
}

// Count quotient edges given a class label per vertex (complete joins mean
// one scalar edge between two classes implies the class pair is an edge).
static u64 quotient_edges(const CSR& g, const std::vector<u32>& cls, const std::vector<u32>& rep) {
  u64 e = 0;
  std::vector<u32> seen;
  for (u32 c = 0; c < rep.size(); ++c) {
    u32 r = rep[c];
    seen.clear();
    for (const u32* p = g.begin(r); p != g.end(r); ++p) {
      u32 d = cls[*p];
      if (d > c) seen.push_back(d);
    }
    std::sort(seen.begin(), seen.end());
    e += std::unique(seen.begin(), seen.end()) - seen.begin();
  }
  return e;
}

static u64 run_labels(const CSR& g, u32 tile, std::vector<u32>& cls, std::vector<u32>& rep) {
  cls.assign(g.n, 0);
  rep.clear();
  for (u32 u = 0; u < g.n; ++u) {
    bool join = u > 0 && (tile == 0 || u % tile != 0) && consecutive_twins(g, u - 1);
    if (!join) rep.push_back(u);
    cls[u] = (u32)rep.size() - 1;
  }
  return rep.size();
}

static u64 global_labels(const CSR& g, std::vector<u32>& cls, std::vector<u32>& rep) {
  // Hash closed rows, then verify by exact comparison within buckets.
  std::unordered_map<u64, std::vector<u32>> buckets;
  buckets.reserve(g.n * 2);
  cls.assign(g.n, UINT32_MAX);
  rep.clear();
  std::vector<u32> row_u, row_v;
  auto closed = [&](u32 u, std::vector<u32>& out) {
    out.assign(g.begin(u), g.end(u));
    out.insert(std::lower_bound(out.begin(), out.end(), u), u);
  };
  for (u32 u = 0; u < g.n; ++u) {
    closed(u, row_u);
    u64 h = 1469598103934665603ull ^ row_u.size();
    for (u32 x : row_u) { h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); }
    auto& bucket = buckets[h];
    bool found = false;
    for (u32 r : bucket) {
      closed(r, row_v);
      if (row_v == row_u) { cls[u] = cls[r]; found = true; break; }
    }
    if (!found) {
      bucket.push_back(u);
      cls[u] = (u32)rep.size();
      rep.push_back(u);
    }
  }
  return rep.size();
}

int main() {
  CSR g = read_mm();
  u64 m = g.adj.size() / 2;
  u64 wedge = 0;
  for (u32 u = 0; u < g.n; ++u) { u64 d = g.deg(u); wedge += d * (d - 1) / 2; }
  std::vector<u32> cls, rep;
  u64 qc = run_labels(g, 0, cls, rep), ec = quotient_edges(g, cls, rep);
  u64 wq = 0;
  {
    // quotient degree per class for intersection-volume proxy
    std::vector<u64> dq(rep.size(), 0);
    std::vector<u32> seen;
    for (u32 c = 0; c < rep.size(); ++c) {
      seen.clear();
      for (const u32* p = g.begin(rep[c]); p != g.end(rep[c]); ++p)
        if (cls[*p] != c) seen.push_back(cls[*p]);
      std::sort(seen.begin(), seen.end());
      dq[c] = std::unique(seen.begin(), seen.end()) - seen.begin();
    }
    for (u64 d : dq) wq += d * (d - (d > 0)) / 2;
  }
  u64 qt = run_labels(g, 1024, cls, rep), et = quotient_edges(g, cls, rep);
  u64 qg = global_labels(g, cls, rep), eg = quotient_edges(g, cls, rep);
  printf("%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", g.n, (unsigned long long)m,
         (unsigned long long)qc, (unsigned long long)ec, (unsigned long long)qt,
         (unsigned long long)et, (unsigned long long)qg, (unsigned long long)eg,
         (unsigned long long)wedge, (unsigned long long)wq);
  return 0;
}
