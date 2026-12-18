#include "../hybrid/api.hpp"
#include "limit.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

// The incumbent kernel's host stub comes from hybrid/device.cu. Launching
// that same registered function keeps the lifetime-matched control identical.
template<bool Unit>
void weighted_forward(int, const int*, const int*, const int*, unsigned long long*);

namespace {
using Count = unsigned long long;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// The module reserves one fixed device region per CUDA context. Concurrent
// callers that miss the try-lock execute using their own stream allocation.
__device__ __align__(256) unsigned char scratch_slot[small_limit::capacity];
std::mutex scratch_mutex;
bool scratch_usable = true; // read and written only while holding scratch_mutex

struct Buffer {
    void* address = nullptr;
    bool ordered = false;
    cudaStream_t stream = cudaStreamPerThread;
    size_t extent;
    std::unique_lock<std::mutex> lease{scratch_mutex, std::defer_lock};
    Buffer(size_t bytes, bool prefer_ordered, bool allow_slot) : extent(bytes) {
        if (prefer_ordered && allow_slot && bytes <= small_limit::capacity && lease.try_lock()) {
            if (scratch_usable) {
                check_cuda(cudaGetSymbolAddress(&address, scratch_slot));
                ordered = true;
                return;
            }
            lease.unlock();
        }
        if (prefer_ordered) {
            auto status = cudaMallocAsync(&address, bytes, stream);
            if (status == cudaSuccess) { ordered = true; return; }
            if (status != cudaErrorNotSupported) check_cuda(status);
            cudaGetLastError();
        }
        stream = cudaStreamLegacy;
        check_cuda(cudaMalloc(&address, bytes));
    }
    void upload(const void* source, size_t bytes) {
        if (ordered) {
            check_cuda(cudaMemcpyAsync(address, source, bytes, cudaMemcpyHostToDevice, stream));
        } else {
            check_cuda(cudaMemcpy(address, source, bytes, cudaMemcpyHostToDevice));
            check_cuda(cudaDeviceSynchronize());
        }
    }
    void read(Count& result, const void* source) {
        if (ordered) {
            check_cuda(cudaMemcpyAsync(&result, source, sizeof(result), cudaMemcpyDeviceToHost, stream));
        } else {
            check_cuda(cudaMemcpy(&result, source, sizeof(result), cudaMemcpyDeviceToHost));
        }
    }
    cudaError_t finish_slot() noexcept {
        // Attempt synchronization even if the clear fails. If the device
        // cannot confirm completion, quarantine this region for this process.
        const auto scrub = cudaMemsetAsync(address, 0, extent, stream);
        const auto done = cudaStreamSynchronize(stream);
        if (scrub != cudaSuccess || done != cudaSuccess) scratch_usable = false;
        address = nullptr;
        lease.unlock();
        return scrub == cudaSuccess ? done : scrub;
    }
    void release() {
        if (lease.owns_lock()) {
            check_cuda(finish_slot());
        } else if (ordered) {
            check_cuda(cudaFreeAsync(address, stream));
            address = nullptr;
            check_cuda(cudaStreamSynchronize(stream));
        } else {
            check_cuda(cudaFree(address));
            address = nullptr;
        }
    }
    ~Buffer() {
        if (address) {
            if (lease.owns_lock()) finish_slot();
            else if (ordered) { cudaFreeAsync(address, stream); cudaStreamSynchronize(stream); }
            else cudaFree(address);
        }
    }
};

template<class Word, bool descriptor>
__global__ void count_small(unsigned q, int bits, const unsigned* rows,
                            const unsigned* widths, const Word* dst, Count* total) {
    const unsigned lane=threadIdx.x%32;
    const unsigned u=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const unsigned mask=descriptor ? (1u<<bits)-1 : ~0u;
    Count count=0;
    if (u<q) {
        const unsigned row=rows[u], end=rows[u+1]&mask;
        for (unsigned i=(row&mask)+lane;i+1<end;i+=32) {
            const unsigned v=dst[i], neighbor=rows[v], stop=rows[v+1]&mask;
            unsigned a=i+1, b=neighbor&mask;
            Count common=0;
            while (a<end && b<stop) {
                const unsigned x=dst[a], y=dst[b];
                if (x==y) common+=descriptor ? (rows[x]>>bits)+1 : widths[x];
                a+=x<=y;
                b+=y<=x;
            }
            count+=(descriptor ? (neighbor>>bits)+1 : widths[v])*common;
        }
        count*=descriptor ? (row>>bits)+1 : widths[u];
    }
    for (int stride=16;stride;stride/=2) count+=__shfl_down_sync(0xffffffffu,count,stride);
    __shared__ Count partial[8];
    if (lane==0) partial[threadIdx.x/32]=count;
    __syncthreads();
    if (threadIdx.x==0) {
        Count subtotal=0;
        for (int i=0;i<8;++i) subtotal+=partial[i];
        if (subtotal) atomicAdd(total,subtotal);
    }
}

Count run(const int* host, int q, int edges, int bits, int word_bytes,
          bool incumbent, bool allow_slot, Phases& phases) {
    if (q<0 || edges<0 || bits < -1 || bits>31 || (word_bytes!=2 && word_bytes!=4))
        throw std::invalid_argument("invalid small quotient descriptor");
    if (!edges) return 0;
    if (!q) throw std::invalid_argument("nonempty quotient requires a source");
    auto start=Clock::now();
    const size_t prefix=size_t(q)+1+(bits<0 ? size_t(q) : 0);
    const size_t bytes=prefix*sizeof(int)+size_t(edges)*word_bytes;
    const size_t padded=(bytes+7)&~size_t(7);
    Buffer buffer(padded+sizeof(Count),true,allow_slot);
    const auto* rows=static_cast<const unsigned*>(buffer.address);
    const auto* widths=bits<0 ? rows+size_t(q)+1 : nullptr;
    const auto* keys=rows+prefix;
    auto* sum=reinterpret_cast<Count*>(static_cast<char*>(buffer.address)+padded);
    buffer.upload(host,bytes);
    phases.transfer_bytes=bytes;
    phases.upload_ms=elapsed(start);
    start=Clock::now();
    check_cuda(cudaMemsetAsync(sum,0,sizeof(Count),buffer.stream));
    const unsigned blocks=(size_t(q)+7)/8;
    if (incumbent) {
        void* args[]={&q,&rows,&widths,&keys,&sum};
        check_cuda(cudaLaunchKernel(reinterpret_cast<const void*>(&weighted_forward<false>),
                                    dim3(blocks),dim3(256),args,0,buffer.stream));
    } else if (word_bytes==2) {
        auto* dst=reinterpret_cast<const uint16_t*>(keys);
        if (bits>=0)
            count_small<uint16_t,true><<<blocks,256,0,buffer.stream>>>(q,bits,rows,widths,dst,sum);
        else count_small<uint16_t,false><<<blocks,256,0,buffer.stream>>>(q,0,rows,widths,dst,sum);
    } else {
        if (bits>=0)
            count_small<uint32_t,true><<<blocks,256,0,buffer.stream>>>(q,bits,rows,widths,keys,sum);
        else count_small<uint32_t,false><<<blocks,256,0,buffer.stream>>>(q,0,rows,widths,keys,sum);
    }
    check_cuda(cudaGetLastError());
    Count answer;
    buffer.read(answer,sum);
    phases.kernel_return_ms=elapsed(start);
    start=Clock::now();
    buffer.release();
    phases.cleanup_ms=elapsed(start);
    return answer;
}
}

unsigned long long gpu_small(const int* host,int q,int edges,int bits,int word_bytes,Phases& phases) {
    return run(host,q,edges,bits,word_bytes,false,true,phases);
}

unsigned long long gpu_small_weighted(const int* host,int q,int edges,Phases& phases) {
    return run(host,q,edges,-1,4,true,true,phases);
}

unsigned long long gpu_small_alloc(const int* host,int q,int edges,int bits,int word_bytes,Phases& phases) {
    return run(host,q,edges,bits,word_bytes,false,false,phases);
}

unsigned long long gpu_small_weighted_alloc(const int* host,int q,int edges,Phases& phases) {
    return run(host,q,edges,-1,4,true,false,phases);
}

// The calibration includes allocation or slot acquisition, full H2D payload,
// 8-byte readback, cleanup (including slot scrub) and synchronization.
double small_copy_trial(const int* host,size_t bytes,bool stream_ordered) {
    if (bytes<sizeof(Count) || bytes>std::numeric_limits<size_t>::max()-15)
        throw std::invalid_argument("invalid copy calibration payload size");
    auto start=Clock::now();
    const size_t padded=(bytes+7)&~size_t(7);
    Buffer buffer(padded+sizeof(Count),stream_ordered,true);
    buffer.upload(host,bytes);
    Count answer;
    buffer.read(answer,buffer.address);
    buffer.release();
    const double ms=elapsed(start);
    if (std::memcmp(&answer,host,sizeof(answer))!=0)
        throw std::runtime_error("copy calibration readback mismatch");
    return ms;
}
