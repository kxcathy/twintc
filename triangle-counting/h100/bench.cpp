// Portable forced-route driver for the H100 experiments (docs/PLAN.md, docs/H100-PLAN.md).
//
// Reuses the frozen small-transfer study code unchanged (its main() is stripped
// at build time) and exposes each route by name, without the deployed selector's
// eight-thread gate, so that every arm runs on any team size and machine.
//
//   bench fixtures
//   bench NAME GRAPH.sg|GRAPH.mtx GOLD BLOCK ROUNDS ARM[,ARM...]
//
// GOLD=0 uses the first arm's answer as the reference; otherwise every call must
// return GOLD. One untimed shuffled warmup round precedes ROUNDS timed rounds.
#include "small-transfer-driver.hpp"
#include "fastpack.hpp"
#include <cuda_runtime_api.h>
unsigned long long gpu_build_count(const int* off, int n, const int* col, long arcs, Phases& ph);

namespace h100 {
const std::vector<std::string> known = {"native", "cpu_policy", "quotient_cpu", "quotient_gpu",
                                        "compact_gpu", "raw_gpu", "policy", "fast_quotient_cpu",
                                        "fast_quotient_gpu", "simple_policy", "native_noreuse",
                                        "raw_gpu_pinned", "oriented_gpu", "gpu_build", "gpu_build_pinned"};

bool uses_gpu(const std::string& arm) {
  return arm == "quotient_gpu" || arm == "compact_gpu" || arm == "raw_gpu" || arm == "policy" ||
         arm == "fast_quotient_gpu" || arm == "simple_policy" || arm == "raw_gpu_pinned" ||
         arm == "gpu_build" || arm == "gpu_build_pinned" ||
         arm == "oriented_gpu";
}

// raw_gpu_pinned reads a copy of the input whose arrays were page-locked once per process,
// outside every timed call: it models an application that already keeps its CSR pinned.
const Input* pinned_input = nullptr;

U64 arm(const Input& g, const std::string& name, Trace& tr) {
  auto& p = tr.phases;
  if (name == "native" || name == "native_noreuse") {  // native-ID counting with the sampled orientation choice
    auto a = Clock::now();
    auto s = placement::sample(g);
    p.select_ms = ms(a, Clock::now());
    // The same three-way choice as placement::native, recorded as the route.
    const bool by_degree = s.id_work > 4 * s.rank_work;
    const bool fused = !by_degree && g.columns.size() < 4ULL * (g.offset.size() - 1) && s.rank_work <= 2;
    p.route = by_degree ? "native_degree" : fused ? "native_fused" : "native_suffix";
    // native_noreuse (ablation): the suffix path without its shortcut that reuses the previous
    // row's count when two consecutive rows have identical forward suffixes.
    if (name == "native_noreuse" && !by_degree && !fused) { p.route = "native_suffix_noreuse"; return suffix_view::count<false>(g); }
    return placement::native(g, s);
  }
  if (name == "cpu_policy") return run(g, "cpu", p);              // calibrated CPU team counter
  if (name == "quotient_cpu") return place(g, "placed_cpu", tr);   // always contract, finish on CPU
  if (name == "quotient_gpu") return study::forced(g, "old_fast", p);  // weighted quotient, bounded transfer
  if (name == "compact_gpu") return study::forced(g, "new", p);   // compact quotient, bounded transfer
  if (name == "raw_gpu") return run(g, "raw", p);                  // original CSR on GPU
  if (name == "raw_gpu_pinned") {                                  // same, from page-locked host memory
    U64 r = run(*pinned_input, "raw", p);
    p.route = "raw_pinned";
    return r;
  }
  if (name == "gpu_build" || name == "gpu_build_pinned") {        // contraction built on the device (gpu_build.cu)
    const Input& in = name == "gpu_build" ? g : *pinned_input;
    U64 r = gpu_build_count(in.offset.data(), int(in.offset.size()) - 1, in.columns.data(), long(in.columns.size()), p);
    p.route = name == "gpu_build" ? "gpu_build" : "gpu_build_pinned";
    return r;
  }
  if (name == "oriented_gpu") return run(g, "oriented_gpu", p);    // host orientation; forward arcs only cross the link
  if (name == "fast_quotient_cpu" || name == "fast_quotient_gpu") {  // prefetching build (fastpack.hpp)
    auto a = Clock::now();
    auto q = fastpack::pack(g);
    p.build_ms = ms(a, Clock::now());
    p.classes = q.groups;
    p.forward_edges = q.edges;
    if (name == "fast_quotient_gpu") {
      p.route = "fast_weighted_gpu";
      return q.correction + gpu_small_weighted(q.data.get(), q.groups, q.edges, p);
    }
    p.route = "fast_packed_cpu";
    a = Clock::now();
    U64 r = q.correction + fastpack::residual(q);
    p.kernel_return_ms = ms(a, Clock::now());
    return r;
  }
  if (name == "simple_policy") {
    // Post-hoc rule (12/03), no fitted parameters: contract if the sampled quotient-to-scalar
    // arc ratio is below the deployed gate's 0.8, then finish on the GPU; otherwise upload
    // the scalar CSR and count on the GPU. The sampling time is charged to the query.
    auto a = Clock::now();
    auto s = placement::sample(g);
    const double select = ms(a, Clock::now());
    U64 r;
    if (s.arc_ratio < 0.80) {
      a = Clock::now();
      auto q = fastpack::pack(g);
      p.build_ms = ms(a, Clock::now());
      p.classes = q.groups;
      p.forward_edges = q.edges;
      r = q.correction + gpu_small_weighted(q.data.get(), q.groups, q.edges, p);
      p.route = "simple_contract_gpu";
    } else {
      r = run(g, "raw", p);
      p.route = "simple_raw_gpu";
    }
    p.select_ms = select;
    return r;
  }
  if (name == "policy") {  // deployed selector (fitted on i7-12700K + RTX 4060 Ti; 8 threads only)
    cost_rule::Price price{};
    return study::route(g, "policy", tr, price);
  }
  throw std::runtime_error("unknown arm " + name);
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream in(s);
  for (std::string item; std::getline(in, item, ',');) {
    if (std::find(known.begin(), known.end(), item) == known.end())
      throw std::runtime_error("unknown arm " + item);
    out.push_back(item);
  }
  return out;
}

// Randomized check: fastpack::pack must reproduce hybrid::pack's payload bit for bit.
// Graphs are lifted from random seeds (each seed vertex becomes a clique of 1-40
// consecutive IDs, so runs of true twins exist and cross 1024-ID tile boundaries),
// with isolated vertices and optional ID shuffles that break runs.
int fastcheck(int trials) {
  std::mt19937 rng(20261201);
  for (int trial = 0; trial < trials; ++trial) {
    const int seed_n = 1 + int(rng() % (trial < trials / 2 ? 60 : 900));
    const double p = std::uniform_real_distribution<double>(0.01, 0.6)(rng);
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
      if (rng() % 10 == 0) continue;  // leave some classes without outside neighbours
      for (int j = i + 1; j < seed_n; ++j)
        if (std::bernoulli_distribution(p)(rng))
          for (int a = first[i]; a < first[i + 1]; ++a)
            for (int b = first[j]; b < first[j + 1]; ++b) adj[a].push_back(b), adj[b].push_back(a);
    }
    std::vector<int> id(n);
    std::iota(id.begin(), id.end(), 0);
    if (trial % 4 == 3) std::shuffle(id.begin(), id.end(), rng);  // break most runs
    Input g;
    g.offset.assign(n + 1, 0);
    std::vector<std::vector<int>> rows(n);
    for (int a = 0; a < n; ++a)
      for (int b : adj[a]) rows[id[a]].push_back(id[b]);
    for (int a = 0; a < n; ++a) {
      std::sort(rows[a].begin(), rows[a].end());
      g.offset[a + 1] = g.offset[a] + int(rows[a].size());
    }
    for (auto& r : rows) g.columns.insert(g.columns.end(), r.begin(), r.end());
    auto h = hybrid::pack(g);
    auto f = fastpack::pack(g);
    if (f.groups != h.groups || f.edges != h.edges || f.correction != h.correction ||
        !std::equal(f.data.get(), f.data.get() + 2 * size_t(f.groups) + 1 + f.edges, h.data.get()))
      throw std::runtime_error("fastcheck: payload differs in trial " + std::to_string(trial));
    if (n <= 400) {  // brute-force count for small graphs
      std::vector<std::vector<char>> m(n, std::vector<char>(n));
      for (int a = 0; a < n; ++a)
        for (int i = g.offset[a]; i < g.offset[a + 1]; ++i) m[a][g.columns[i]] = 1;
      U64 brute = 0;
      for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
          if (m[a][b])
            for (int c = b + 1; c < n; ++c) brute += m[a][c] && m[b][c];
      if (fastpack::residual(f) + f.correction != brute)
        throw std::runtime_error("fastcheck: wrong count in trial " + std::to_string(trial));
      Phases ph;
      if (gpu_build_count(g.offset.data(), n, g.columns.data(), long(g.columns.size()), ph) != brute)
        throw std::runtime_error("fastcheck: gpu_build wrong count in trial " + std::to_string(trial));
    }
  }
  return trials;
}
}  // namespace h100

int main(int argc, char** argv) {
  omp_set_dynamic(0);
  std::cout << std::setprecision(12);
  if (argc == 2 && std::string(argv[1]) == "fixtures") {
    warm_cuda();
    study::fixtures();
    std::cout << "fixtures passed\n";
    return 0;
  }
  if (argc >= 2 && std::string(argv[1]) == "fastcheck") {
    for (int threads : {1, 3, 8}) {
      omp_set_num_threads(threads);
      std::cout << "fastcheck passed " << h100::fastcheck(argc > 2 ? std::stoi(argv[2]) : 400) << " graphs at "
                << threads << " threads\n";
    }
    return 0;
  }
  if (argc != 7) {
    std::cerr << "usage: bench fixtures | bench NAME GRAPH GOLD BLOCK ROUNDS ARM[,ARM...]\n";
    return 2;
  }
  const std::string name = argv[1], path = argv[2];
  auto g = path.size() >= 4 && path.substr(path.size() - 4) == ".mtx" ? read_matrix(argv[2]) : load(argv[2]);
  U64 gold = std::stoull(argv[3]);
  // TC_REPLICATE=k (weak scaling): replace the input by k disjoint copies, untimed. IDs of copy c
  // are shifted by c*n, so each copy keeps its consecutive runs; the reference count is k*GOLD.
  if (const char* rep = std::getenv("TC_REPLICATE"); rep && std::atoi(rep) > 1) {
    const int k = std::atoi(rep), n0 = int(g.offset.size()) - 1;
    const long arcs = long(g.columns.size());
    if (arcs * k >= (1L << 31)) throw std::runtime_error("TC_REPLICATE: too many arcs for 32-bit offsets");
    Input r;
    r.offset.resize(size_t(k) * n0 + 1);
    r.columns.resize(size_t(k) * arcs);
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < k; ++c) {
      for (int u = 0; u <= n0; ++u) r.offset[size_t(c) * n0 + u] = int(c * arcs) + g.offset[u];
      for (long i = 0; i < arcs; ++i) r.columns[size_t(c) * arcs + i] = c * n0 + g.columns[i];
    }
    g = std::move(r);
    gold *= U64(k);
  }
  const int block = std::stoi(argv[4]), rounds = std::stoi(argv[5]);
  auto arms = h100::split(argv[6]);
  if (std::any_of(arms.begin(), arms.end(), h100::uses_gpu)) warm_cuda();
  Input pinned_copy;
  if (std::find(arms.begin(), arms.end(), "raw_gpu_pinned") != arms.end() ||
      std::find(arms.begin(), arms.end(), "gpu_build_pinned") != arms.end()) {
    pinned_copy = g;
    if (cudaHostRegister(pinned_copy.offset.data(), pinned_copy.offset.size() * sizeof(int), cudaHostRegisterDefault) != cudaSuccess ||
        cudaHostRegister(pinned_copy.columns.data(), pinned_copy.columns.size() * sizeof(int), cudaHostRegisterDefault) != cudaSuccess)
      throw std::runtime_error("cudaHostRegister failed");
    h100::pinned_input = &pinned_copy;
  }
  const int threads = omp_get_max_threads();
  if (gold == 0) {  // reference from the first arm, outside the timed rounds
    Trace tr;
    gold = h100::arm(g, arms.front(), tr);
  }
  std::mt19937 rng(20261201 + 1013 * block);
  // TC_SCHEDULE=interleaved (default): each round shuffles all arms, as in the
  // earlier studies. TC_SCHEDULE=grouped: arms in shuffled order, each with its
  // own warmup immediately followed by its timed rounds, so CPU-only arms do not
  // sit between consecutive GPU calls (GPU clocks and the stream allocator pool
  // otherwise depend on the arm mix).
  const char* schedule_env = std::getenv("TC_SCHEDULE");
  const bool grouped = schedule_env && std::string(schedule_env) == "grouped";
  std::vector<std::pair<int, std::string>> calls;
  if (grouped) {
    std::shuffle(arms.begin(), arms.end(), rng);
    for (const auto& a : arms)
      for (int rep = -1; rep < rounds; ++rep) calls.push_back({rep, a});
  } else {
    for (int rep = -1; rep < rounds; ++rep) {
      std::shuffle(arms.begin(), arms.end(), rng);
      for (const auto& a : arms) calls.push_back({rep, a});
    }
  }
  // TC_COLD=1: no warm-up call; every timed call is the first query of its route in this process
  // (the CUDA context is still created beforehand, as for every route).
  const char* cold_env = std::getenv("TC_COLD");
  const bool cold = cold_env && std::string(cold_env) == "1";
  for (const auto& [rep, a] : calls) {
    if (cold && rep < 0) continue;
    {
      Trace tr;
      auto start = Clock::now();
      U64 result = h100::arm(g, a, tr);
      double full = ms(start, Clock::now());
      if (result != gold) throw std::runtime_error(name + " wrong count in " + a);
      if (rep < 0) continue;
      const auto& p = tr.phases;
      std::cout << name << ',' << block << ',' << rep << ',' << threads << ',' << a << ',' << p.route << ','
                << result << ',' << full << ',' << p.build_ms << ',' << p.select_ms + tr.stage1_ms + tr.stage2_ms
                << ',' << p.upload_ms << ',' << p.kernel_return_ms << ',' << p.cleanup_ms << ','
                << p.transfer_bytes << ',' << p.classes << ',' << p.forward_edges << '\n';
    }
  }
  return 0;
}
