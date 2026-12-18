#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <omp.h>
#include "tribit-upstream.cuh"

struct Graph {
    std::vector<int> offsets, neighbors;
};

Graph read_csr(const char* path) {
    std::ifstream f(path,std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    uint64_t n, arcs;
    f.read(reinterpret_cast<char*>(&n),8);
    f.read(reinterpret_cast<char*>(&arcs),8);
    if (n >= INT_MAX || arcs >= INT_MAX) throw std::runtime_error("CSR exceeds int32");
    Graph g;
    g.offsets.resize(n+1);
    g.neighbors.resize(arcs);
    f.read(reinterpret_cast<char*>(g.offsets.data()),4*(n+1));
    f.read(reinterpret_cast<char*>(g.neighbors.data()),4*arcs);
    if (g.offsets.back() != static_cast<int>(arcs)) throw std::runtime_error("invalid input CSR");
    return g;
}

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

static double host_prep_ms = 0;  // host-side preparation of the last query (reported, not used for timing)
uint64_t query(const Graph& g, bool skip_sorted) {
    const auto prep_begin = std::chrono::steady_clock::now();
    const int n = g.offsets.size()-1;
    std::vector<int> starts(n), offsets(n+1);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        auto upper = std::upper_bound(g.neighbors.begin()+g.offsets[u],g.neighbors.begin()+g.offsets[u+1],u);
        starts[u] = upper-g.neighbors.begin();
        offsets[u+1] = g.offsets[u+1]-starts[u];
    }
    for(int u=0;u<n;++u) offsets[u+1] += offsets[u];
    std::vector<uint64_t> zipped(offsets[n]);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        auto pos=offsets[u];
        for(int k=starts[u];k<g.offsets[u+1];++k)
            zipped[pos++] = (uint64_t(u)<<32) | uint32_t(g.neighbors[k]);
    }
    N=32ULL*((n+31ULL)/32ULL);
    check(cudaMemcpyToSymbol(d_N,&N,sizeof(N)));
    host_prep_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-prep_begin).count();
    auto ans = count_triangles(std::move(zipped),offsets[n],{},false,skip_sorted);
    check(cudaGetLastError());
    return ans;
}

int main(int argc,char** argv) {
    if(argc!=5) return 2;
    try {
        const Graph graph=read_csr(argv[1]);
        std::string mode=argv[2];
        if(mode!="tribit" && mode!="tribit_sorted") return 2;
        auto gold=std::stoull(argv[3]);
        int rounds=std::stoi(argv[4]);
        check(cudaFree(nullptr));
        cudaMemPool_t pool;
        check(cudaDeviceGetDefaultMemPool(&pool,0));
        uint64_t threshold=UINT64_MAX;
        check(cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&threshold));
        using Clock=std::chrono::steady_clock;
        for(int r=0;r<=rounds;++r) {
            auto begin=Clock::now();
            auto result=query(graph,mode=="tribit_sorted");
            check(cudaDeviceSynchronize());
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
            std::printf("QUERY %d %llu %.9f\n",r,(unsigned long long)result,ms);
            std::printf("PREP %d %.9f\n",r,host_prep_ms);  // host-side preparation inside the query
            std::fflush(stdout);
            if(result!=gold) return 3;
        }
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
