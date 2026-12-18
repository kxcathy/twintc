#pragma once
#include "api.hpp"
#include <immintrin.h>
namespace hybrid {
// TC_TILE_SIZE: compile-time override for the tile-size ablation (P17); default unchanged.
#ifndef TC_TILE_SIZE
#define TC_TILE_SIZE 1024
#endif
constexpr int tile_size=TC_TILE_SIZE;

// The two sorted open rows of adjacent true twins disagree in exactly one slot,
// containing a+1 and a respectively. Find the first unequal SIMD group and then
// verify the untouched suffix. Identical open rows are false twins.
inline bool twins(const Input& g,int a) {
    int lo=g.offset[a],mid=g.offset[a+1],hi=g.offset[a+2],d=mid-lo;
    if(!d||hi-mid!=d)return false;
    const int* x=g.columns.data()+lo;const int* y=g.columns.data()+mid;
    if((x[0]!=y[0] && (x[0]!=a+1 || y[0]!=a)) ||
       (x[d-1]!=y[d-1] && (x[d-1]!=a+1 || y[d-1]!=a))) return false;
    int i=0;
    for(;i+8<=d;i+=8) {
        auto xx=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+i));
        auto yy=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y+i));
        unsigned equal=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(xx,yy))));
        if(equal!=255){i+=__builtin_ctz((~equal)&255u);break;}
    }
    while(i<d && x[i]==y[i])++i;
    return i<d && x[i]==a+1 && y[i]==a &&
           std::equal(x+i+1,x+d,y+i+1);
}
struct Packed {
    std::unique_ptr<int[]> data;
    int groups=0,edges=0;
    U64 correction=0;
};
struct Tile {
    std::vector<int> destinations;
    int groups=0,base=0,edge_offset=0;
    U64 correction=0;
};
inline Packed pack(const Input& g) {
    const int n=int(g.offset.size())-1,tiles=(n+tile_size-1)/tile_size;
    std::unique_ptr<int[]> ids(new int[n]),width(new int[n]),offset(new int[n]);
    std::vector<Tile> parts(tiles);
    Packed out;
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for(int t=0;t<tiles;++t) {
            const int first=t*tile_size,end=std::min(n,first+tile_size);auto& part=parts[t];
            for(int u=first;u<end;){
                int v=u+1;
                while(v<end && twins(g,v-1))++v;
                int w=v-u;width[u]=w;ids[u]=part.groups++;
                const U64 s=w;
                part.correction+=choose3(s)+choose2(s)*(degree(g,u)+1-w);
                u=v;
            }
        }
        #pragma omp single
        {
            for(auto& tile:parts){tile.base=out.groups;out.groups+=tile.groups;out.correction+=tile.correction;}
        }
        #pragma omp for schedule(static)
        for(int t=0;t<tiles;++t) {
            const int first=t*tile_size,end=std::min(n,first+tile_size);auto& part=parts[t];
            part.destinations.reserve(std::max(8,part.groups*6));
            for(int u=first;u<end;u+=width[u]){
                offset[u]=int(part.destinations.size());
                if(g.offset[u]==g.offset[u+1])continue;
                auto lo=g.columns.data()+g.offset[u],last=g.columns.data()+g.offset[u+1];
                auto p=std::lower_bound(lo,last,u+width[u]);
                for(;p!=last;){
                    const int v=*p;part.destinations.push_back(parts[v/tile_size].base+ids[v]);p+=width[v];
                }
            }
        }
        #pragma omp single
        {
            for(auto& tile:parts){tile.edge_offset=out.edges;out.edges+=int(tile.destinations.size());}
            out.data.reset(new int[2*size_t(out.groups)+1+out.edges]);
            out.data[out.groups]=out.edges;
        }
        #pragma omp for schedule(static)
        for(int t=0;t<tiles;++t){
            const int first=t*tile_size,end=std::min(n,first+tile_size);auto& part=parts[t];
            for(int u=first;u<end;u+=width[u]){
                int i=part.base+ids[u];out.data[i]=part.edge_offset+offset[u];out.data[out.groups+1+i]=width[u];
            }
            std::copy(part.destinations.begin(),part.destinations.end(),out.data.get()+2*size_t(out.groups)+1+part.edge_offset);
        }
    }
    return out;
}
inline U64 weighted(const Input& g,Phases& phase){
    auto start=Clock::now();auto q=pack(g);
    phase.build_ms=ms(start,Clock::now());phase.classes=q.groups;phase.forward_edges=q.edges;phase.route="hybrid";
    return q.correction+gpu_weighted(q.data.get(),q.groups,q.edges,false,phase);
}

// The identical host-built quotient lets us isolate the cost of executing its
// remaining intersections on the GPU versus using the available CPU workers.
inline U64 weighted_cpu(const Input& g,Phases& phase) {
    auto start=Clock::now();auto q=pack(g);
    phase.build_ms=ms(start,Clock::now());phase.classes=q.groups;phase.forward_edges=q.edges;phase.route="packed_cpu";
    const int* off=q.data.get();const int* w=off+q.groups+1;const int* dst=w+q.groups;
    U64 total=0;start=Clock::now();
    #pragma omp parallel reduction(+:total)
    {
        std::vector<int> mark(q.groups,-1);
        #pragma omp for schedule(dynamic,64)
        for(int u=0;u<q.groups;++u){
            U64 sum=0;
            for(int i=off[u];i<off[u+1];++i)mark[dst[i]]=u;
            for(int i=off[u];i+1<off[u+1];++i){
                int v=dst[i];U64 common=0;
                for(int j=off[v];j<off[v+1];++j)if(mark[dst[j]]==u)common+=w[dst[j]];
                sum+=U64(w[v])*common;
            }
            total+=U64(w[u])*sum;
        }
    }
    phase.kernel_return_ms=ms(start,Clock::now());
    return total+q.correction;
}

// Remove the reverse arc of each edge on the CPU; retain every original ID.
// This control pays for host orientation but requires no per-vertex weights.
inline U64 oriented_gpu(const Input& g,Phases& phase) {
    auto start=Clock::now();
    const int n=int(g.offset.size())-1,e=int(g.columns.size()/2),tiles=(n+tile_size-1)/tile_size;
    std::unique_ptr<int[]> host(new int[size_t(n)+1+e]);
    std::vector<int> starts(n),prefix(tiles+1);
    int* dst=host.get()+n+1;
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for(int t=0;t<tiles;++t){
            int count=0;
            for(int u=t*tile_size;u<std::min(n,(t+1)*tile_size);++u){
                auto end=g.columns.begin()+g.offset[u+1];
                int first=std::upper_bound(g.columns.begin()+g.offset[u],end,u)-g.columns.begin();
                starts[u]=first;host[u]=count;count+=g.offset[u+1]-first;
            }
            prefix[t+1]=count;
        }
        #pragma omp single
        {
            std::partial_sum(prefix.begin(),prefix.end(),prefix.begin());host[n]=e;
        }
        #pragma omp for schedule(static)
        for(int t=0;t<tiles;++t){
            for(int u=t*tile_size;u<std::min(n,(t+1)*tile_size);++u){
                host[u]+=prefix[t];
                std::copy(g.columns.begin()+starts[u],g.columns.begin()+g.offset[u+1],dst+host[u]);
            }
        }
    }
    phase.build_ms=ms(start,Clock::now());phase.classes=n;phase.forward_edges=e;phase.route="oriented_gpu";
    return gpu_weighted(host.get(),n,e,true,phase);
}
}
