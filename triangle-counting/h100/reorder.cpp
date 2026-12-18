// Order sensitivity of consecutive contraction (12/03 review, W8).
//   reorder GRAPH.sg NAME  ->  CSV rows: graph,order,n,m,q,e_q
// For the natural order, a degree order (stable, by decreasing degree, as GAP relabels),
// reverse Cuthill-McKee (per component, from a minimum-degree vertex, neighbours by
// increasing degree) and a random permutation, relabel the graph and count the runs q and
// quotient edges e_q of consecutive true twins inside 1,024-ID tiles, exactly as the builder
// certifies them. Single-threaded and CPU-only.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct G { std::vector<int64_t> off; std::vector<int> col; };

static G load_sg(const char* path) {
  std::ifstream f(path, std::ios::binary);
  char directed = 0; int64_t arcs = 0, n = 0;
  f.read(&directed, 1); f.read(reinterpret_cast<char*>(&arcs), 8); f.read(reinterpret_cast<char*>(&n), 8);
  if (!f || directed) throw std::runtime_error("expected an undirected GAP .sg file");
  G g; g.off.resize(n + 1); g.col.resize(arcs);
  f.read(reinterpret_cast<char*>(g.off.data()), 8 * (n + 1));
  f.read(reinterpret_cast<char*>(g.col.data()), 4 * arcs);
  if (!f || g.off[n] != arcs) throw std::runtime_error("truncated .sg file");
  return g;
}

// new_id[v] = position of v in the new order
static G relabel(const G& g, const std::vector<int>& new_id) {
  const int n = int(g.off.size()) - 1;
  std::vector<int> old(n);
  for (int v = 0; v < n; ++v) old[new_id[v]] = v;
  G h; h.off.assign(n + 1, 0); h.col.resize(g.col.size());
  for (int u = 0; u < n; ++u) h.off[u + 1] = h.off[u] + (g.off[old[u] + 1] - g.off[old[u]]);
  for (int u = 0; u < n; ++u) {
    int64_t k = h.off[u];
    for (int64_t i = g.off[old[u]]; i < g.off[old[u] + 1]; ++i) h.col[k++] = new_id[g.col[i]];
    std::sort(h.col.begin() + h.off[u], h.col.begin() + h.off[u + 1]);
  }
  return h;
}

// Same predicate as the builder: rows of a and a+1 have equal length and differ in exactly
// one slot, holding a+1 in a's row and a in a+1's row.
static bool twins(const G& g, int a) {
  const int64_t lo = g.off[a], mid = g.off[a + 1], hi = g.off[a + 2], d = mid - lo;
  if (!d || hi - mid != d) return false;
  int miss = -1;
  for (int64_t i = 0; i < d; ++i)
    if (g.col[lo + i] != g.col[mid + i]) { if (miss >= 0) return false; miss = int(i); }
  return miss >= 0 && g.col[lo + miss] == a + 1 && g.col[mid + miss] == a;
}

static void count(const G& g, int64_t& q, int64_t& eq) {
  const int n = int(g.off.size()) - 1, tile = 1024;
  std::vector<int> run(n);
  q = 0;
  for (int u = 0; u < n; ++u) {
    if (u == 0 || u % tile == 0 || !twins(g, u - 1)) ++q;
    run[u] = int(q - 1);
  }
  // Quotient edges: distinct neighbour runs of each run's first member, other than itself.
  eq = 0;
  for (int u = 0; u < n; ++u) {
    if (u && run[u] == run[u - 1]) continue;
    int prev = -1;
    for (int64_t i = g.off[u]; i < g.off[u + 1]; ++i) {
      const int r = run[g.col[i]];
      if (r != run[u] && r != prev) { ++eq; prev = r; }
    }
  }
  eq /= 2;
}

int main(int argc, char** argv) {
  if (argc != 3) { std::fprintf(stderr, "usage: reorder GRAPH.sg NAME\n"); return 2; }
  const G g = load_sg(argv[1]);
  const int n = int(g.off.size()) - 1;
  const int64_t m = int64_t(g.col.size()) / 2;
  auto deg = [&](int v) { return g.off[v + 1] - g.off[v]; };
  auto report = [&](const char* order, const G& h) {
    int64_t q, eq; count(h, q, eq);
    std::printf("%s,%s,%d,%lld,%lld,%lld\n", argv[2], order, n, (long long)m, (long long)q, (long long)eq);
    std::fflush(stdout);
  };
  report("natural", g);
  std::vector<int> by(n), id(n);
  std::iota(by.begin(), by.end(), 0);
  std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return deg(a) > deg(b); });
  for (int i = 0; i < n; ++i) id[by[i]] = i;
  report("degree", relabel(g, id));
  // Reverse Cuthill-McKee.
  std::vector<int> order; order.reserve(n);
  std::vector<char> seen(n, 0);
  std::vector<int> start(n);
  std::iota(start.begin(), start.end(), 0);
  std::stable_sort(start.begin(), start.end(), [&](int a, int b) { return deg(a) < deg(b); });
  std::vector<int> nb;
  for (int s : start) {
    if (seen[s]) continue;
    seen[s] = 1; size_t head = order.size(); order.push_back(s);
    while (head < order.size()) {
      const int u = order[head++];
      nb.clear();
      for (int64_t i = g.off[u]; i < g.off[u + 1]; ++i) if (!seen[g.col[i]]) { seen[g.col[i]] = 1; nb.push_back(g.col[i]); }
      std::stable_sort(nb.begin(), nb.end(), [&](int a, int b) { return deg(a) < deg(b); });
      order.insert(order.end(), nb.begin(), nb.end());
    }
  }
  for (int i = 0; i < n; ++i) id[order[n - 1 - i]] = i;
  report("rcm", relabel(g, id));
  std::iota(id.begin(), id.end(), 0);
  std::shuffle(id.begin(), id.end(), std::mt19937(20261203));
  report("random", relabel(g, id));
  return 0;
}
