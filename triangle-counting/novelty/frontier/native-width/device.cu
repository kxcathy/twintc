#include "../hybrid/api.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace {
using Count=unsigned long long;
using Clock=std::chrono::steady_clock;
double ms_since(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Allocation {
    int* p=nullptr;
    ~Allocation() { if (p) cudaFree(p); }
};

// A destination always has the same encoded key across the graph.
// Comparing complete unsigned keys preserves both membership and native order.
template<bool Gather,bool Plain>
__device__ unsigned arc_width(unsigned key, unsigned mask, int bits, const int* widths) {
    if constexpr (Plain) return widths[key];
    if constexpr (Gather) return widths[key>>bits];
    const unsigned tag=key&mask;
    if (tag!=mask) return tag+1;
    return widths[key>>bits];
}

template<class Word,bool Gather,bool Plain>
__global__ void count_native(int q,int bits,const int* off,const int* widths,
                             const Word* dst,Count* total) {
    const int lane=threadIdx.x%32;
    const int u=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const unsigned mask=(1u<<bits)-1;
    Count count=0;
    if (u<q) {
        const int end=off[u+1];
        for (int i=off[u]+lane;i+1<end;i+=32) {
            const unsigned vk=dst[i], v=Plain ? vk : vk>>bits;
            int a=i+1, b=off[v];
            const int stop=off[v+1];
            Count common=0;
            while (a<end && b<stop) {
                const unsigned x=dst[a], y=dst[b];
                if (x==y) common+=arc_width<Gather,Plain>(x,mask,bits,widths);
                a+=x<=y;
                b+=y<=x;
            }
            count+=arc_width<Gather,Plain>(vk,mask,bits,widths)*common;
        }
        count*=widths[u];
    }
    for (int stride=16;stride;stride/=2)
        count+=__shfl_down_sync(0xffffffffu,count,stride);
    __shared__ Count partial[8];
    if (lane==0) partial[threadIdx.x/32]=count;
    __syncthreads();
    if (threadIdx.x==0) {
        Count sum=0;
        for (int i=0;i<8;++i) sum+=partial[i];
        if (sum) atomicAdd(total,sum);
    }
}

template<bool Gather,bool Plain=false>
Count run(const int* host,int q,int edges,int bits,int word_bytes,Phases& phase) {
    if (!edges) return 0;
    if ((word_bytes!=2 && word_bytes!=4) || bits<0 || bits>10)
        throw std::invalid_argument("invalid native width encoding");
    auto start=Clock::now();
    const size_t prefix=2*size_t(q)+1;
    const size_t bytes=prefix*sizeof(int)+size_t(edges)*word_bytes;
    const size_t padded=(bytes+7)&~size_t(7);
    Allocation memory;
    checked(cudaMalloc(&memory.p,padded+sizeof(Count)));
    int* off=memory.p;
    const int* widths=off+size_t(q)+1;
    const int* payload=off+prefix;
    auto* sum=reinterpret_cast<Count*>(reinterpret_cast<char*>(off)+padded);
    checked(cudaMemcpy(off,host,bytes,cudaMemcpyHostToDevice));
    checked(cudaDeviceSynchronize());
    phase.upload_ms=ms_since(start);
    phase.transfer_bytes=bytes;
    start=Clock::now();
    checked(cudaMemset(sum,0,sizeof(Count)));
    const unsigned blocks=(size_t(q)+7)/8;
    if (word_bytes==2)
        count_native<uint16_t,Gather,Plain><<<blocks,256>>>(q,bits,off,widths,
                reinterpret_cast<const uint16_t*>(payload),sum);
    else
        count_native<uint32_t,Gather,Plain><<<blocks,256>>>(q,bits,off,widths,
                reinterpret_cast<const uint32_t*>(payload),sum);
    checked(cudaGetLastError());
    Count answer;
    checked(cudaMemcpy(&answer,sum,sizeof(answer),cudaMemcpyDeviceToHost));
    phase.kernel_return_ms=ms_since(start);
    start=Clock::now();
    checked(cudaFree(memory.p));
    memory.p=nullptr;
    phase.cleanup_ms=ms_since(start);
    return answer;
}
} // namespace

unsigned long long gpu_native_width(const int* host,int q,int edges,int bits,int word_bytes,Phases& phase) {
    return run<false>(host,q,edges,bits,word_bytes,phase);
}
unsigned long long gpu_native_gather(const int* host,int q,int edges,int bits,int word_bytes,Phases& phase) {
    return run<true>(host,q,edges,bits,word_bytes,phase);
}

unsigned long long gpu_native_plain(const int* host,int q,int edges,int bits,int word_bytes,Phases& phase) {
    return run<true,true>(host,q,edges,bits,word_bytes,phase);
}
