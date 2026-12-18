#include "api.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using U64=unsigned long long;
void check(cudaError_t status){
    if(status!=cudaSuccess){ fprintf(stderr,"%s\n",cudaGetErrorString(status)); exit(1); }
}
template<class T>T* device_alloc(size_t n){
    T* p=nullptr;check(cudaMalloc(&p,n*sizeof(T)));return p;
}
__device__ int lower(const int* col,int l,int r,int key){
    while(l<r){int mid=l+(r-l)/2;if(col[mid]<key)l=mid+1;else r=mid;}
    return l;
}
__global__ void split_rows(int n,const int* off,const int* col,int* start){
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u<n)start[u]=lower(col,off[u],off[u+1],u+1);
}
__global__ void count_forward(int n,const int* off,const int* col,const int* start,U64* total){
    int lane=threadIdx.x%32;
    int u=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    U64 count=0;
    if(u<n){
        int end=off[u+1];
        for(int i=start[u]+lane;i+1<end;i+=32){
            int v=col[i],a=i+1,b=start[v],stop=off[v+1];
            while(a<end && b<stop){
                int x=col[a],y=col[b];
                if(x==y)++count;
                a+=x<=y;b+=y<=x;
            }
        }
    }
    for(int d=16;d;d/=2)count+=__shfl_down_sync(0xffffffff,count,d);
    __shared__ U64 sums[8];
    if(lane==0)sums[threadIdx.x/32]=count;
    __syncthreads();
    if(threadIdx.x==0){U64 s=0;for(int i=0;i<8;++i)s+=sums[i];if(s)atomicAdd(total,s);}
}
__global__ void find_heads(int n,const int* off,const int* col,unsigned char* head){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=n)return;
    head[b]=1;if(b==0)return;
    int a=b-1,lo=off[a],hi=off[b],next=off[b+1],d=hi-lo;
    if(d==0 || next-hi!=d)return;
    int k=lower(col,lo,hi,b)-lo;
    if(k==d || col[lo+k]!=b || col[hi+k]!=a)return;
    for(int j=0;j<d;++j)if(j!=k && col[lo+j]!=col[hi+j])return;
    head[b]=0;
}
__global__ void run_index(int n,const int* off,const int* col,const unsigned char* head,int* w,int* start){
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=n)return;
    if(!head[u]){w[u]=0;start[u]=off[u+1];return;}
    int end=u+1;while(end<n && !head[end])++end;
    w[u]=end-u;start[u]=lower(col,off[u],off[u+1],end);
}
// One warp handles each scalar source ID. At a run head, only representative
// destinations spawn intersections. Each intersection jumps by both run widths.
__global__ void count_runs(int n,const int* off,const int* col,const int* w,const int* start,U64* total){
    int lane=threadIdx.x%32,u=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    U64 count=0;
    if(u<n && w[u]){
        U64 s=w[u];int end=off[u+1];
        if(!lane){
            if(s>=3)count+=s*(s-1)*(s-2)/6;
            count+=s*(s-1)/2*(off[u+1]-off[u]+1-s);
        }
        for(int i=start[u]+lane;i<end;i+=32){
            int v=col[i],vw=w[v];if(!vw)continue;
            int j=i+vw,k=start[v],stop=off[v+1];U64 matched=0;
            while(j<end && k<stop){
                int x=col[j],y=col[k];if(x==y)matched+=w[x];
                if(x<=y)j+=w[x];
                if(y<=x)k+=w[y];
            }
            count+=s*vw*matched;
        }
    }
    for(int d=16;d;d/=2)count+=__shfl_down_sync(0xffffffff,count,d);
    __shared__ U64 sums[8];
    if(lane==0)sums[threadIdx.x/32]=count;
    __syncthreads();
    if(threadIdx.x==0){U64 s=0;for(int i=0;i<8;++i)s+=sums[i];if(s)atomicAdd(total,s);}
}

template<bool Unit>
__global__ void weighted_forward(int q,const int* off,const int* weights,const int* dst,U64* total) {
    const int u=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    U64 ans=0;
    if(u<q){
        int end=off[u+1];
        for(int i=off[u]+lane;i+1<end;i+=32){
            const int v=dst[i];int a=i+1,b=off[v],last=off[v+1];
            U64 common=0;
            while(a<end && b<last){
                int x=dst[a],y=dst[b];
                if(x==y)common+=Unit?1:weights[x];
                a+=x<=y;b+=y<=x;
            }
            ans+=U64(Unit?1:weights[v])*common;
        }
        if(!Unit)ans*=weights[u];
    }
    for(int d=16;d;d/=2)ans+=__shfl_down_sync(0xffffffff,ans,d);
    __shared__ U64 sums[8];
    if(!lane)sums[threadIdx.x/32]=ans;
    __syncthreads();
    if(!threadIdx.x){U64 s=0;for(int i=0;i<8;++i)s+=sums[i];if(s)atomicAdd(total,s);}
}
using Timer=std::chrono::steady_clock;
static double elapsed(Timer::time_point start){return std::chrono::duration<double,std::milli>(Timer::now()-start).count();}
void warm_cuda(){check(cudaFree(nullptr));}
U64 gpu_weighted(const int* host,int q,int edges,bool unit,Phases& phase) {
    if(!edges)return 0;
    auto start=Timer::now();
    size_t words=(unit?1:2)*size_t(q)+1+edges;
    // Append the reduction word with 8-byte alignment.
    size_t padded=(words+1)&~size_t(1);
    int* data=device_alloc<int>(padded+2);
    U64* sum=reinterpret_cast<U64*>(data+padded);
    check(cudaMemcpy(data,host,words*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    phase.upload_ms=elapsed(start);phase.transfer_bytes=words*sizeof(int);
    start=Timer::now();
    check(cudaMemset(sum,0,sizeof(U64)));
    if(unit)weighted_forward<true><<<(q+7)/8,256>>>(q,data,nullptr,data+q+1,sum);
    else weighted_forward<false><<<(q+7)/8,256>>>(q,data,data+q+1,data+2*size_t(q)+1,sum);
    check(cudaGetLastError());
    U64 answer;check(cudaMemcpy(&answer,sum,sizeof(answer),cudaMemcpyDeviceToHost));
    phase.kernel_return_ms=elapsed(start);start=Timer::now();
    check(cudaFree(data));phase.cleanup_ms=elapsed(start);
    return answer;
}
U64 gpu_raw(const int* offsets,int n,const int* col,int arcs,bool runs,Phases& phase) {
    if(!arcs)return 0;
    auto start=Timer::now();
    size_t words=size_t(n)+1+arcs;size_t padded=(words+1)&~size_t(1);
    int* data=device_alloc<int>(padded+2+n+(runs?size_t(n)+(n+3)/4:0));
    int* edges=data+n+1;
    U64* sum=reinterpret_cast<U64*>(data+padded);
    int* starts=data+padded+2;
    check(cudaMemcpy(data,offsets,(size_t(n)+1)*4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(edges,col,size_t(arcs)*4,cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    phase.upload_ms=elapsed(start);phase.transfer_bytes=words*4;
    start=Timer::now();
    check(cudaMemset(sum,0,sizeof(U64)));
    if(runs){
        int* width=starts+n;auto heads=reinterpret_cast<unsigned char*>(width+n);
        find_heads<<<(n+255)/256,256>>>(n,data,edges,heads);check(cudaGetLastError());
        run_index<<<(n+255)/256,256>>>(n,data,edges,heads,width,starts);check(cudaGetLastError());
        count_runs<<<(n+7)/8,256>>>(n,data,edges,width,starts,sum);
    }else{
        split_rows<<<(n+255)/256,256>>>(n,data,edges,starts);check(cudaGetLastError());
        count_forward<<<(n+7)/8,256>>>(n,data,edges,starts,sum);
    }
    check(cudaGetLastError());
    U64 answer;check(cudaMemcpy(&answer,sum,sizeof(answer),cudaMemcpyDeviceToHost));
    phase.kernel_return_ms=elapsed(start);start=Timer::now();
    check(cudaFree(data));phase.cleanup_ms=elapsed(start);
    return answer;
}
