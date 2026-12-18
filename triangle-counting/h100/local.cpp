// Per-vertex (local) triangle counts on the weighted consecutive-twin quotient (12/03).
//
// For a vertex x in run a of width w (members share closed rows, so they share t(x)):
//   t_a = C(w-1, 2) + (w-1) * D_a + E_a,
//   D_a = sum_{b in N(a)} w_b                     (scalar neighbors outside a)
//   E_a = sum_{b in N(a)} C(w_b, 2) + sum_{b<c in N(a), b~c} w_b w_c   (scalar edges among them)
// The last sum is collected from quotient triangles: each triangle (a,b,c) adds w_b w_c to a,
// w_a w_c to b and w_a w_b to c. Members of a run are consecutive IDs, so expanding t_a to the
// n vertices is a sequential write.
//
//   local check [TRIALS]                       random graphs vs brute force
//   local NAME GRAPH.sg GOLD BLOCK ROUNDS      time scalar and quotient local counts (8 threads)
// Output rows: name,block,rep,threads,arm,ms,build_ms,count_ms,expand_ms,sum/3
#include "small-transfer-driver.hpp"
#include "fastpack.hpp"
#include <atomic>

namespace local {
inline void add(U64& x, U64 v) { __atomic_fetch_add(&x, v, __ATOMIC_RELAXED); }

// Scalar baseline: ID-oriented marker count (as the native kernel), each triangle u<v<w found
// once from u; u accumulates privately, v and w by relaxed atomic adds.
inline void scalar(const Input& g, std::vector<U64>& t) {
  const int n = int(g.offset.size()) - 1;
  const int *off = g.offset.data(), *col = g.columns.data();
  std::fill(t.begin(), t.end(), 0);
  #pragma omp parallel
  {
    std::vector<int> mark(n, -1);
    #pragma omp for schedule(dynamic, 64)
    for (int u = 0; u < n; ++u) {
      const int* f = std::upper_bound(col + off[u], col + off[u + 1], u);
      const int* e = col + off[u + 1];
      for (const int* p = f; p < e; ++p) mark[*p] = u;
      U64 mine = 0;
      for (const int* p = f; p < e; ++p) {
        const int v = *p;
        const int* fv = std::upper_bound(col + off[v], col + off[v + 1], v);
        U64 here = 0;
        for (const int* q = fv; q < col + off[v + 1]; ++q)
          if (mark[*q] == u) { ++here; add(t[*q], 1); }
        if (here) { mine += here; add(t[v], here); }
      }
      if (mine) add(t[u], mine);
    }
  }
}

// Scalar baseline without atomics: per-thread counters for v and w, then a parallel reduction.
inline void scalar_private(const Input& g, std::vector<U64>& t) {
  const int n = int(g.offset.size()) - 1;
  const int *off = g.offset.data(), *col = g.columns.data();
  const int T = omp_get_max_threads();
  std::vector<std::vector<U64>> part(T);
  #pragma omp parallel
  {
    auto& mine = part[omp_get_thread_num()];
    mine.assign(n, 0);
    std::vector<int> mark(n, -1);
    #pragma omp for schedule(dynamic, 64)
    for (int u = 0; u < n; ++u) {
      const int* f = std::upper_bound(col + off[u], col + off[u + 1], u);
      const int* e = col + off[u + 1];
      for (const int* p = f; p < e; ++p) mark[*p] = u;
      U64 cu = 0;
      for (const int* p = f; p < e; ++p) {
        const int v = *p;
        const int* fv = std::upper_bound(col + off[v], col + off[v + 1], v);
        U64 here = 0;
        for (const int* q = fv; q < col + off[v + 1]; ++q)
          if (mark[*q] == u) { ++here; ++mine[*q]; }
        cu += here; mine[v] += here;
      }
      mine[u] += cu;
    }
    #pragma omp for schedule(static)
    for (int x = 0; x < n; ++x) {
      U64 s = 0;
      for (int k = 0; k < T; ++k) s += part[k][x];
      t[x] = s;
    }
  }
}

struct Times { double build = 0, count = 0, expand = 0; };

inline void quotient(const Input& g, std::vector<U64>& t, Times& tm) {
  auto a0 = Clock::now();
  auto p = fastpack::pack(g);
  auto a1 = Clock::now();
  const int q = p.groups;
  const int *row = p.data.get(), *w = row + q + 1, *dest = w + q;
  std::vector<U64> D(q, 0), E(q, 0);
  #pragma omp parallel
  {
    std::vector<int> mark(q, -1);
    #pragma omp for schedule(dynamic, 64)
    for (int a = 0; a < q; ++a) {
      const U64 wa = U64(w[a]);
      U64 da = 0, ea = 0;
      for (int k = row[a]; k < row[a + 1]; ++k) {  // forward quotient edges a->b
        const int b = dest[k];
        const U64 wb = U64(w[b]);
        da += wb; ea += wb * (wb - 1) / 2;
        add(D[b], wa); add(E[b], wa * (wa - 1) / 2);
        mark[b] = a;
      }
      for (int k = row[a]; k < row[a + 1]; ++k) {  // triangles a<b<c
        const int b = dest[k];
        const U64 wb = U64(w[b]);
        U64 cb = 0;
        for (int j = row[b]; j < row[b + 1]; ++j) {
          const int c = dest[j];
          if (mark[c] != a) continue;
          const U64 wc = U64(w[c]);
          ea += wb * wc; cb += wc;
          add(E[c], wa * wb);
        }
        if (cb) add(E[b], wa * cb);
      }
      add(D[a], da); add(E[a], ea);
    }
  }
  auto a2 = Clock::now();
  // Run a covers IDs [first_a, first_a + w_a); runs are numbered in ID order.
  std::vector<int> first(q + 1, 0);
  for (int a = 0; a < q; ++a) first[a + 1] = first[a] + w[a];
  #pragma omp parallel for schedule(static)
  for (int a = 0; a < q; ++a) {
    const U64 wa = U64(w[a]), m1 = wa - 1;
    const U64 ta = m1 * (m1 - 1) / 2 + m1 * D[a] + E[a];
    for (int x = first[a]; x < first[a + 1]; ++x) t[x] = ta;
  }
  auto a3 = Clock::now();
  tm.build = ms(a0, a1); tm.count = ms(a1, a2); tm.expand = ms(a2, a3);
}

Input random_graph(std::mt19937& rng, int trial, int trials) {
  const int seed_n = 1 + int(rng() % (trial < trials / 2 ? 50 : 300));
  const double pr = std::uniform_real_distribution<double>(0.01, 0.6)(rng);
  std::vector<int> width(seed_n), first(seed_n + 1, 0);
  for (int i = 0; i < seed_n; ++i) {
    const unsigned r = rng() % 100;
    width[i] = r < 50 ? 1 : r < 90 ? 1 + int(rng() % 6) : 1 + int(rng() % 40);
    first[i + 1] = first[i] + width[i];
  }
  const int n = first[seed_n];
  std::vector<std::vector<int>> adj(n);
  for (int i = 0; i < seed_n; ++i) {
    for (int a = first[i]; a < first[i + 1]; ++a)
      for (int b = a + 1; b < first[i + 1]; ++b) adj[a].push_back(b), adj[b].push_back(a);
    for (int j = i + 1; j < seed_n; ++j)
      if (std::bernoulli_distribution(pr)(rng))
        for (int a = first[i]; a < first[i + 1]; ++a)
          for (int b = first[j]; b < first[j + 1]; ++b) adj[a].push_back(b), adj[b].push_back(a);
  }
  std::vector<int> id(n);
  std::iota(id.begin(), id.end(), 0);
  if (trial % 4 == 3) std::shuffle(id.begin(), id.end(), rng);
  Input g;
  g.offset.assign(n + 1, 0);
  std::vector<std::vector<int>> rows(n);
  for (int a = 0; a < n; ++a) for (int b : adj[a]) rows[id[a]].push_back(id[b]);
  for (int a = 0; a < n; ++a) { std::sort(rows[a].begin(), rows[a].end()); g.offset[a + 1] = g.offset[a] + int(rows[a].size()); }
  for (auto& r : rows) g.columns.insert(g.columns.end(), r.begin(), r.end());
  return g;
}

int check(int trials) {
  std::mt19937 rng(20261203);
  for (int trial = 0; trial < trials; ++trial) {
    Input g = random_graph(rng, trial, trials);
    const int n = int(g.offset.size()) - 1;
    std::vector<std::vector<char>> m(n, std::vector<char>(n));
    for (int a = 0; a < n; ++a) for (int i = g.offset[a]; i < g.offset[a + 1]; ++i) m[a][g.columns[i]] = 1;
    std::vector<U64> brute(n, 0), s(n), s2(n), qv(n);
    for (int a = 0; a < n; ++a)
      for (int b = a + 1; b < n; ++b)
        if (m[a][b])
          for (int c = b + 1; c < n; ++c)
            if (m[a][c] && m[b][c]) ++brute[a], ++brute[b], ++brute[c];
    Times tm;
    scalar(g, s);
    scalar_private(g, s2);
    quotient(g, qv, tm);
    if (s != brute) throw std::runtime_error("local check: scalar differs in trial " + std::to_string(trial));
    if (s2 != brute) throw std::runtime_error("local check: scalar_private differs in trial " + std::to_string(trial));
    if (qv != brute) throw std::runtime_error("local check: quotient differs in trial " + std::to_string(trial));
  }
  return trials;
}
}  // namespace local

int main(int argc, char** argv) {
  omp_set_dynamic(0);
  std::cout << std::setprecision(12);
  if (argc >= 2 && std::string(argv[1]) == "check") {
    for (int threads : {1, 3, 8}) {
      omp_set_num_threads(threads);
      std::cout << "local check passed " << local::check(argc > 2 ? std::stoi(argv[2]) : 300) << " graphs at "
                << threads << " threads\n";
    }
    return 0;
  }
  if (argc != 6) { std::cerr << "usage: local check [T] | local NAME GRAPH.sg GOLD BLOCK ROUNDS\n"; return 2; }
  const std::string name = argv[1];
  auto g = load(argv[2]);
  const U64 gold = std::stoull(argv[3]);
  const int block = std::stoi(argv[4]), rounds = std::stoi(argv[5]);
  const int n = int(g.offset.size()) - 1, threads = omp_get_max_threads();
  std::vector<U64> ts(n), tp(n), tq(n);
  std::vector<std::string> arms = {"scalar_local", "scalar_private_local", "quotient_local"};
  std::mt19937 rng(20261203 + 1013 * block);
  for (int rep = -1; rep < rounds; ++rep) {
    std::shuffle(arms.begin(), arms.end(), rng);
    for (const auto& a : arms) {
      local::Times tm;
      auto start = Clock::now();
      if (a == "scalar_local") local::scalar(g, ts);
      else if (a == "scalar_private_local") local::scalar_private(g, tp);
      else local::quotient(g, tq, tm);
      const double full = ms(start, Clock::now());
      if (rep < 0) continue;
      const auto& t = a == "scalar_local" ? ts : a == "scalar_private_local" ? tp : tq;
      U64 sum = 0;
      for (U64 x : t) sum += x;
      if (sum != 3 * gold) throw std::runtime_error(name + " wrong local sum in " + a);
      std::cout << name << ',' << block << ',' << rep << ',' << threads << ',' << a << ',' << full << ','
                << tm.build << ',' << tm.count << ',' << tm.expand << ',' << sum / 3 << '\n';
    }
  }
  if (ts != tq || tp != tq) throw std::runtime_error(name + ": scalar and quotient local counts differ");
  return 0;
}
