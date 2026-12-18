// Phase profile of the weighted-quotient build (hybrid::pack), for the build-cost study.
//   buildprof GRAPH.sg [ROUNDS]
// Prints, per round: stream-read floor, certification pass, emit pass, scatter pass,
// and the unmodified hybrid::pack / small_transfer::pack for reference.
#include "small-transfer-driver.hpp"
#include "fastpack.hpp"
#include <sstream>

namespace prof {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }

// Bandwidth floor: one parallel pass over offsets and columns.
U64 stream(const Input& g) {
  U64 s = 0;
  const long m = long(g.columns.size());
  #pragma omp parallel for reduction(+ : s) schedule(static)
  for (long i = 0; i < m; ++i) s += unsigned(g.columns[i]);
  return s;
}

struct Times { double cert = 0, sum1 = 0, emit = 0, sum2 = 0, scatter = 0; };

hybrid::Packed pack(const Input& g, Times& tm) {
  using namespace hybrid;
  const int n = int(g.offset.size()) - 1, tiles = (n + tile_size - 1) / tile_size;
  std::unique_ptr<int[]> ids(new int[n]), width(new int[n]), offset(new int[n]);
  std::vector<Tile> parts(tiles);
  Packed out;
  double t0 = now_ms(), t1 = 0, t2 = 0, t3 = 0, t4 = 0;
  #pragma omp parallel
  {
    #pragma omp for schedule(static)
    for (int t = 0; t < tiles; ++t) {
      const int first = t * tile_size, end = std::min(n, first + tile_size);
      auto& part = parts[t];
      for (int u = first; u < end;) {
        int v = u + 1;
        while (v < end && twins(g, v - 1)) ++v;
        int w = v - u; width[u] = w; ids[u] = part.groups++;
        const U64 s = w;
        part.correction += choose3(s) + choose2(s) * (degree(g, u) + 1 - w);
        u = v;
      }
    }
    #pragma omp single
    {
      t1 = now_ms();
      for (auto& tile : parts) { tile.base = out.groups; out.groups += tile.groups; out.correction += tile.correction; }
      t2 = now_ms();
    }
    #pragma omp for schedule(static)
    for (int t = 0; t < tiles; ++t) {
      const int first = t * tile_size, end = std::min(n, first + tile_size);
      auto& part = parts[t];
      part.destinations.reserve(std::max(8, part.groups * 6));
      for (int u = first; u < end; u += width[u]) {
        offset[u] = int(part.destinations.size());
        if (g.offset[u] == g.offset[u + 1]) continue;
        auto lo = g.columns.data() + g.offset[u], last = g.columns.data() + g.offset[u + 1];
        auto p = std::lower_bound(lo, last, u + width[u]);
        for (; p != last;) { const int v = *p; part.destinations.push_back(parts[v / tile_size].base + ids[v]); p += width[v]; }
      }
    }
    #pragma omp single
    {
      t3 = now_ms();
      for (auto& tile : parts) { tile.edge_offset = out.edges; out.edges += int(tile.destinations.size()); }
      out.data.reset(new int[2 * size_t(out.groups) + 1 + out.edges]);
      out.data[out.groups] = out.edges;
      t4 = now_ms();
    }
    #pragma omp for schedule(static)
    for (int t = 0; t < tiles; ++t) {
      const int first = t * tile_size, end = std::min(n, first + tile_size);
      auto& part = parts[t];
      for (int u = first; u < end; u += width[u]) {
        int i = part.base + ids[u]; out.data[i] = part.edge_offset + offset[u]; out.data[out.groups + 1 + i] = width[u];
      }
      std::copy(part.destinations.begin(), part.destinations.end(), out.data.get() + 2 * size_t(out.groups) + 1 + part.edge_offset);
    }
  }
  double t5 = now_ms();
  tm = {t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4};
  return out;
}

// Twin-check statistics (serial, untimed): how much row data certification touches.
void twin_stats(const Input& g) {
  const int n = int(g.offset.size()) - 1;
  U64 calls = 0, hits = 0, hit_words = 0;
  for (int a = 0; a + 1 < n; ++a) {
    if ((a + 1) % hybrid::tile_size == 0) continue;
    ++calls;
    if (hybrid::twins(g, a)) { ++hits; hit_words += 2 * U64(degree(g, a)); }
  }
  U64 fwd = 0, intile = 0;
  for (int u = 0; u < n;) {
    int z = u + 1;
    while (z < n && z % hybrid::tile_size && hybrid::twins(g, z - 1)) ++z;
    const int* hi = g.columns.data() + g.offset[u + 1];
    const int* s = std::lower_bound(g.columns.data() + g.offset[u], hi, z);
    const int tile_end = (u / hybrid::tile_size + 1) * hybrid::tile_size;
    fwd += hi - s;
    intile += std::lower_bound(s, hi, tile_end) - s;
    u = z;
  }
  std::cout << "# forward entries scanned by emit " << fwd << ", inside the representative's tile " << intile
            << " (" << 100.0 * intile / std::max<U64>(fwd, 1) << "%)\n";
  std::cout << "# twin checks " << calls << ", true " << hits << " (" << 100.0 * hits / std::max<U64>(calls, 1)
            << "%), words compared on true twins " << hit_words << " of " << g.columns.size() << " columns\n";
}
}  // namespace prof

int main(int argc, char** argv) {
  omp_set_dynamic(0);
  if (argc < 2) { std::cerr << "usage: buildprof GRAPH.sg [ROUNDS]\n"; return 2; }
  auto g = load(argv[1]);
  const int rounds = argc > 2 ? std::stoi(argv[2]) : 5;
  // TC_VARIANTS=0,1,2,...: compare fastpack builder variants (see fastpack::variant), each checked
  // bit for bit against hybrid::pack, variants interleaved within every round.
  if (const char* list = std::getenv("TC_VARIANTS")) {
    std::vector<int> vs;
    for (std::stringstream in(list); in.good();) { std::string x; std::getline(in, x, ','); if (!x.empty()) vs.push_back(std::stoi(x)); }
    auto h = hybrid::pack(g);
    std::cout << "round,variant,threads,stream_ms,pack_ms,cert_ms,emit_ms,scatter_ms\n";
    for (int r = -1; r < rounds; ++r) {
      double a = prof::now_ms(); volatile U64 s = prof::stream(g); (void)s;
      const double stream_ms = prof::now_ms() - a;
      for (size_t k = 0; k < vs.size(); ++k) {  // rotate the variant order every round
        const int v = vs[(k + size_t(r + 1)) % vs.size()];
        fastpack::variant = v;
        a = prof::now_ms(); auto f = fastpack::pack(g); const double fp = prof::now_ms() - a;
        if (f.groups != h.groups || f.edges != h.edges || f.correction != h.correction ||
            !std::equal(f.data.get(), f.data.get() + 2 * size_t(f.groups) + 1 + f.edges, h.data.get()))
          throw std::runtime_error("fastpack variant " + std::to_string(v) + " differs from hybrid::pack");
        if (r < 0) continue;
        std::cout << r << ',' << v << ',' << omp_get_max_threads() << ',' << stream_ms << ',' << fp << ','
                  << fastpack::phase_ms[1] - fastpack::phase_ms[0] << ',' << fastpack::phase_ms[2] - fastpack::phase_ms[1]
                  << ',' << fastpack::phase_ms[3] - fastpack::phase_ms[2] << '\n';
      }
    }
    return 0;
  }
  prof::twin_stats(g);
  std::cout << "round,stream_ms,cert_ms,sum1_ms,emit_ms,alloc_ms,scatter_ms,prof_total_ms,hybrid_pack_ms,small_pack_ms,fast_pack_ms,fast_cert_ms,fast_emit_ms,fast_scatter_ms,native_ms\n";
  for (int r = -1; r < rounds; ++r) {
    double a = prof::now_ms(); volatile U64 s = prof::stream(g); (void)s;
    double stream_ms = prof::now_ms() - a;
    prof::Times tm; auto q = prof::pack(g, tm);
    a = prof::now_ms(); auto h = hybrid::pack(g); double hp = prof::now_ms() - a;
    a = prof::now_ms(); auto c = small_transfer::pack(g); double sp = prof::now_ms() - a;
    a = prof::now_ms(); auto f = fastpack::pack(g); double fp = prof::now_ms() - a;
    if (f.groups != h.groups || f.edges != h.edges || f.correction != h.correction ||
        !std::equal(f.data.get(), f.data.get() + 2 * size_t(f.groups) + 1 + f.edges, h.data.get()))
      throw std::runtime_error("fastpack payload differs from hybrid::pack");
    a = prof::now_ms(); auto smp = placement::sample(g); volatile U64 nv = placement::native(g, smp); (void)nv;
    double nat = prof::now_ms() - a;
    if (q.groups != h.groups || q.edges != h.edges || q.correction != h.correction) throw std::runtime_error("mismatch");
    if (r < 0) continue;
    std::cout << r << ',' << stream_ms << ',' << tm.cert << ',' << tm.sum1 << ',' << tm.emit << ',' << tm.sum2 << ','
              << tm.scatter << ',' << tm.cert + tm.sum1 + tm.emit + tm.sum2 + tm.scatter << ',' << hp << ',' << sp << ',' << fp << ',' << fastpack::phase_ms[1] - fastpack::phase_ms[0] << ',' << fastpack::phase_ms[2] - fastpack::phase_ms[1] << ',' << fastpack::phase_ms[3] - fastpack::phase_ms[2] << ','
              << nat << '\n';
  }
}
