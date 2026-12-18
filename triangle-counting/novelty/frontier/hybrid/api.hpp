#pragma once
#include <cstddef>
#include <cstdint>
struct Phases {
    double select_ms=0,build_ms=0,upload_ms=0,kernel_return_ms=0,cleanup_ms=0;
    std::uint64_t transfer_bytes=0;
    int classes=0,forward_edges=0;
    const char* route="";
};
void warm_cuda();
// Packed payload has q+1 forward offsets, q class weights, then destinations.
unsigned long long gpu_weighted(const int* payload,int q,int edges,bool unit,Phases& phases);
unsigned long long gpu_raw(const int* offsets,int n,const int* columns,int arcs,bool runs,Phases& phases);
