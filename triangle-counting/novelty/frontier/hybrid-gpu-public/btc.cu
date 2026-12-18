// Host CSR adapter for BTC-TC's public Lite-Adaptive driver.
#include <btc/btc.h>
#include <btc/operations/tc_16x32_adaptive.h>
#include <btc/operations/tc_16x128_adaptive.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using Matrix = btc::CooMatrix<int,float,btc::device_memory>;
using Clock = std::chrono::steady_clock;
struct Graph { std::vector<int> off, adj; };

static void checked(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
static Graph read_csr(const char* path) {
    std::ifstream in(path, std::ios::binary);
    uint64_t n = 0, arcs = 0;
    in.read(reinterpret_cast<char*>(&n), 8);
    in.read(reinterpret_cast<char*>(&arcs), 8);
    if (!in || n >= INT_MAX || arcs >= INT_MAX) throw std::runtime_error("invalid dimensions");
    Graph g;
    g.off.resize(n+1);
    g.adj.resize(arcs);
    in.read(reinterpret_cast<char*>(g.off.data()), 4*(n+1));
    in.read(reinterpret_cast<char*>(g.adj.data()), 4*arcs);
    if (!in || g.off.front() != 0 || g.off.back() != int(arcs)) throw std::runtime_error("invalid CSR");
    return g;
}

static void lower_coo(const Graph& g, Matrix& a) {
    const int n = g.off.size()-1;
    std::vector<int> end(n+1);
    #pragma omp parallel for schedule(static)
    for (int u=0; u<n; ++u) {
        auto start = g.adj.begin()+g.off[u];
        end[u+1] = std::lower_bound(start, g.adj.begin()+g.off[u+1], u)-start;
    }
    std::partial_sum(end.begin(), end.end(), end.begin());
    std::vector<int> row(end.back()), col(end.back());
    #pragma omp parallel for schedule(static)
    for (int u=0; u<n; ++u) {
        std::fill(row.begin()+end[u], row.begin()+end[u+1], u);
        std::copy_n(g.adj.begin()+g.off[u], end[u+1]-end[u], col.begin()+end[u]);
    }
    a.num_rows=a.num_cols=n;
    a.num_entries=end.back();
    a.row_indices.assign(row.begin(),row.end());
    a.column_indices.assign(col.begin(),col.end());
}

static float last_kernel_ms = 0;  // BTC-TC's own adaptive-kernel time of the last count (reported, not used for timing)
static double last_upload_ms = 0; // host-to-device copy of the scalar CSR inside the last query (off/auto modes)
static uint64_t count(const Graph& g, bool canonical) {
    Matrix a;
    if (canonical) lower_coo(g,a);
    else {
        btc::CsrMatrix<int,float,btc::device_memory> csr;
        csr.num_rows=csr.num_cols=int(g.off.size()-1);
        csr.num_entries=int(g.adj.size());
        // P17: time the upload separately; query minus upload = the graph already on the device.
        checked(cudaDeviceSynchronize());
        const auto up=Clock::now();
        csr.row_pointers.assign(g.off.begin(),g.off.end());
        csr.column_indices.assign(g.adj.begin(),g.adj.end());
        checked(cudaDeviceSynchronize());
        last_upload_ms=std::chrono::duration<double,std::milli>(Clock::now()-up).count();
        csr.values.assign(g.adj.size(),1.0f);
        btc::convert_csr_to_coo(a,csr);
        csr.free();
        btc::preprocess_for_triangle_counting(a,false,true,"");
    }
    if (!a.num_entries) return 0;
    float ms=0;
    uint64_t answer;
    if (float(a.num_entries)/a.num_rows < 15.0f || a.num_rows < 50000) {
        btc::BCSR_16x32_Device b;
        btc::convert_coo_to_bcsr_16x32_gpu(b,a);
        answer=btc::count_triangles_16x32_adaptive(b,40000,&ms);
        b.free();
    } else {
        btc::BCSR_16x128_Device b;
        btc::convert_coo_to_bcsr_16x128_gpu(b,a);
        answer=btc::count_triangles_16x128_adaptive(b,2048,&ms);
        b.free();
    }
    checked(cudaGetLastError());
    last_kernel_ms = ms;
    return answer;
}

int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("usage: btc INPUT.bin {auto|off|lower|autopin|offpin}");
    std::string mode=argv[2];
    // autopin/offpin (P17): auto/off with the input CSR page-locked once per process,
    // outside the timed queries, exactly as our Raw-P and C-Dev routes.
    const bool pin = mode=="autopin" || mode=="offpin";
    if (mode!="auto" && mode!="off" && mode!="lower" && !pin) throw std::runtime_error("invalid mode");
    setenv("BTC_REORDER",(mode=="auto"||mode=="autopin")?"9":"0",1);
    auto g=read_csr(argv[1]);
    checked(cudaFree(nullptr));
    if (pin) {
        checked(cudaHostRegister(g.off.data(),g.off.size()*sizeof(int),cudaHostRegisterDefault));
        checked(cudaHostRegister(g.adj.data(),g.adj.size()*sizeof(int),cudaHostRegisterDefault));
    }
    for (int round=-1; round<3; ++round) {
        auto start=Clock::now();
        auto answer=count(g,mode=="lower");
        checked(cudaDeviceSynchronize());
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        std::printf("RESULT,%s,%d,%llu,%.6f\n",mode.c_str(),round,(unsigned long long)answer,ms);
        std::printf("KERNEL,%s,%d,%.6f\n",mode.c_str(),round,double(last_kernel_ms));
        if (mode!="lower") std::printf("UPLOAD,%s,%d,%.6f\n",mode.c_str(),round,last_upload_ms);
    }
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
