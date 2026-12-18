// Convert a GAP .sg symmetric CSR into a METIS graph file (1-based rows) for GKTc.
// Usage: sg2metis IN.sg OUT.graph
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
  if (argc != 3) { std::fprintf(stderr, "usage: sg2metis IN.sg OUT.graph\n"); return 2; }
  FILE* f = std::fopen(argv[1], "rb");
  if (!f) { std::perror(argv[1]); return 1; }
  char directed; int64_t arcs, n;
  if (std::fread(&directed, 1, 1, f) != 1 || std::fread(&arcs, 8, 1, f) != 1 || std::fread(&n, 8, 1, f) != 1) return 1;
  std::vector<int64_t> off(n + 1); std::vector<int32_t> col(arcs);
  if (std::fread(off.data(), 8, n + 1, f) != size_t(n + 1) || std::fread(col.data(), 4, arcs, f) != size_t(arcs)) return 1;
  std::fclose(f);
  if (directed || off[n] != arcs) { std::fprintf(stderr, "bad .sg\n"); return 1; }
  FILE* o = std::fopen(argv[2], "w");
  std::vector<char> buf(1 << 24); std::setvbuf(o, buf.data(), _IOFBF, buf.size());
  std::fprintf(o, "%lld %lld\n", (long long)n, (long long)(arcs / 2));
  for (int64_t u = 0; u < n; ++u) {
    for (int64_t i = off[u]; i < off[u + 1]; ++i) std::fprintf(o, i == off[u] ? "%d" : " %d", col[i] + 1);
    std::fputc('\n', o);
  }
  return std::fclose(o) == 0 ? 0 : 1;
}
