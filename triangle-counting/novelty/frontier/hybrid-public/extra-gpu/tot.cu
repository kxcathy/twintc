#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include <tot.h>

struct Graph {
    std::vector<int> offsets, neighbors;
    int n() const { return static_cast<int>(offsets.size()) - 1; }
};

Graph read_graph(const char* path) {
    std::ifstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    uint64_t n, m;
    f.read(reinterpret_cast<char*>(&n), 8);
    f.read(reinterpret_cast<char*>(&m), 8);
    if (n >= INT_MAX || m >= INT_MAX) throw std::runtime_error("ToT requires int32 indices");
    Graph g;
    g.offsets.resize(n + 1);
    g.neighbors.resize(m);
    f.read(reinterpret_cast<char*>(g.offsets.data()), 4*(n+1));
    f.read(reinterpret_cast<char*>(g.neighbors.data()), 4*m);
    if (g.offsets.back() != static_cast<int>(m)) throw std::runtime_error("invalid CSR boundary");
    return g;
}

using GpuCOO = tot::CooMatrix<int, float, tot::device_memory>;
using GpuCSR = tot::CsrMatrix<int, float, tot::device_memory>;
using Clock = std::chrono::steady_clock;

void upload(std::vector<int> const& source, thrust::device_vector<int>& dest) {
    CHECK_CUDA(cudaMemcpy(thrust::raw_pointer_cast(dest.data()), source.data(),
                          source.size()*sizeof(int), cudaMemcpyHostToDevice));
}

// A sorted simple graph already guarantees that all neighbors above u form a suffix.
void host_upper_coo(const Graph& g, GpuCOO& coo) {
    int n = g.n();
    std::vector<int> starts(n), offsets(n + 1);
    #pragma omp parallel for schedule(static)
    for (int u = 0; u < n; ++u) {
        auto first = g.neighbors.begin() + g.offsets[u];
        auto last = g.neighbors.begin() + g.offsets[u+1];
        auto upper = std::upper_bound(first,last,u);
        starts[u] = static_cast<int>(upper - g.neighbors.begin());
        offsets[u+1] = static_cast<int>(last - upper);
    }
    for (int u = 0; u < n; ++u) offsets[u+1] += offsets[u];
    std::vector<int> rows(offsets[n]), cols(offsets[n]);
    #pragma omp parallel for schedule(static)
    for (int u = 0; u < n; ++u) {
        std::fill(rows.begin()+offsets[u], rows.begin()+offsets[u+1], u);
        std::copy(g.neighbors.begin()+starts[u], g.neighbors.begin()+g.offsets[u+1], cols.begin()+offsets[u]);
    }
    coo.resize(n,n,offsets[n]);
    upload(rows, coo.row_indices);
    upload(cols, coo.column_indices);
    thrust::fill(coo.values.begin(),coo.values.end(),1.0f);
}

size_t query(const Graph& g, const std::string& mode) {
    GpuCOO coo;
    if (mode == "host_upper") {
        host_upper_coo(g,coo);
    } else {
        GpuCSR device;
        device.resize(g.n(), g.n(), g.neighbors.size());
        upload(g.offsets,device.row_pointers);
        upload(g.neighbors,device.column_indices);
        thrust::fill(device.values.begin(),device.values.end(),1.0f);
        tot::convert_csr_to_coo(coo,device);
        device.free();
        if (mode == "upper") tot::extract_upper_triangular(coo);
    }
    tot::BitmapCOO<int,float,tot::bmp64_t,4,tot::device_memory> matrix;
    tot::convert_coo2bmp(coo,matrix);
    auto count = tot::count_triangles_on_tensors(matrix,matrix,matrix);
    return mode == "full" ? count / 6 : count;
}

int main(int argc,char** argv) {
    if(argc!=5) return 2;
    try {
        const Graph g = read_graph(argv[1]);
        const std::string mode = argv[2];
        if(mode != "full" && mode != "upper" && mode != "host_upper") return 2;
        auto gold = std::stoull(argv[3]);
        int rounds = std::stoi(argv[4]);
        CHECK_CUDA(cudaFree(nullptr));
        for(int r = 0; r <= rounds; ++r) {
            auto start = Clock::now();
            auto answer = query(g,mode);
            CHECK_CUDA(cudaDeviceSynchronize());
            auto stop = Clock::now();
            auto elapsed = std::chrono::duration<double,std::milli>(stop-start).count();
            std::printf("QUERY %d %zu %.9f\n",r,answer,elapsed);
            std::fflush(stdout);
            if(answer != gold) return 3;
        }
    } catch(const std::exception& err) {
        std::fprintf(stderr,"%s\n",err.what());
        return 1;
    }
}
