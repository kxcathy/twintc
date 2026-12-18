#include "../hybrid/api.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <stdexcept>

unsigned long long gpu_native_plain(const int*,int,int,int,int,Phases&);

namespace {
using Count=unsigned long long;
using Clock=std::chrono::steady_clock;
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Allocation {
    uint32_t* rows=nullptr;
    ~Allocation() { if (rows) cudaFree(rows); }
};

// For rows u and v the same loads supply the row starts and class widths.
// A match k still needs a read of rows[k] to recover its exact width.
template<class Word>
__global__ void count_offset(int q,int bits,const uint32_t* rows,const Word* keys,Count* total) {
    const unsigned lane=threadIdx.x%32;
    const unsigned u=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const unsigned mask=(1u<<bits)-1;
    Count count=0;
    if (u<unsigned(q)) {
        const unsigned row=rows[u], end=rows[u+1]&mask;
        for (unsigned i=(row&mask)+lane;i+1<end;i+=32) {
            const unsigned v=keys[i], neighbor=rows[v], stop=rows[v+1]&mask;
            unsigned a=i+1,b=neighbor&mask;
            Count common=0;
            while (a<end && b<stop) {
                const unsigned x=keys[a], y=keys[b];
                if (x==y) common+=(rows[x]>>bits)+1;
                a+=x<=y;
                b+=y<=x;
            }
            count+=((neighbor>>bits)+1)*common;
        }
        count*=(row>>bits)+1;
    }
    for (int stride=16;stride;stride/=2)
        count+=__shfl_down_sync(0xffffffffu,count,stride);
    __shared__ Count partial[8];
    if (lane==0) partial[threadIdx.x/32]=count;
    __syncthreads();
    if (threadIdx.x==0) {
        Count subtotal=0;
        for (int i=0;i<8;++i) subtotal+=partial[i];
        if (subtotal) atomicAdd(total,subtotal);
    }
}
} // namespace

unsigned long long gpu_native_offset(const int* host,int q,int edges,int bits,int word_bytes,
                                     Phases& phase) {
    if (!edges) return 0;
    if (bits==-1) return gpu_native_plain(host,q,edges,0,word_bytes,phase);
    if (bits<0 || bits>31 || (word_bytes!=2 && word_bytes!=4))
        throw std::invalid_argument("invalid packed offset representation");
    auto start=Clock::now();
    const size_t prefix=size_t(q)+1;
    const size_t bytes=prefix*sizeof(int)+size_t(edges)*word_bytes;
    const size_t padded=(bytes+7)&~size_t(7);
    Allocation memory;
    checked(cudaMalloc(&memory.rows,padded+sizeof(Count)));
    const auto* keys=memory.rows+prefix;
    auto* total=reinterpret_cast<Count*>(reinterpret_cast<char*>(memory.rows)+padded);
    checked(cudaMemcpy(memory.rows,host,bytes,cudaMemcpyHostToDevice));
    checked(cudaDeviceSynchronize());
    phase.transfer_bytes=bytes;
    phase.upload_ms=milliseconds(start);
    start=Clock::now();
    checked(cudaMemset(total,0,sizeof(Count)));
    const unsigned blocks=(size_t(q)+7)/8;
    if (word_bytes==2)
        count_offset<uint16_t><<<blocks,256>>>(q,bits,memory.rows,
                                              reinterpret_cast<const uint16_t*>(keys),total);
    else count_offset<uint32_t><<<blocks,256>>>(q,bits,memory.rows,keys,total);
    checked(cudaGetLastError());
    Count answer;
    checked(cudaMemcpy(&answer,total,sizeof(answer),cudaMemcpyDeviceToHost));
    phase.kernel_return_ms=milliseconds(start);
    start=Clock::now();
    checked(cudaFree(memory.rows));
    memory.rows=nullptr;
    phase.cleanup_ms=milliseconds(start);
    return answer;
}
