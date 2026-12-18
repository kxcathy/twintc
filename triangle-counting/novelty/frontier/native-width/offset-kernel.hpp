#pragma once
#include "kernel.hpp"
#include <cstring>

unsigned long long gpu_native_offset(const int*, int, int, int, int, Phases&);

namespace native_offset {
struct Pack {
    native_width::Storage data;
    int groups=0, edges=0, offset_bits=0, word_bytes=0;
    U64 correction=0;
};

// The end sentinel must hold edges itself, including at powers of two.
inline int offset_bits_for(int edges,int max_width) {
    if (edges<0 || max_width<1) return -1;
    const int bits=edges==0 ? 0 : 32-__builtin_clz(unsigned(edges));
    return uint64_t(max_width)<=(uint64_t(1)<<(32-bits)) ? bits : -1;
}

namespace detail {
struct Head { int width, rank; };
struct Tile {
    int groups=0, base=0, capacity=0, edge_count=0, edge_base=0, max_width=1;
    U64 correction=0;
    std::unique_ptr<std::byte[]> storage;
};

// Each forward scalar entry can emit at most one quotient arc. The capacity
// computed while finding forward row starts is safe even for singleton classes.
template<class Word>
inline void emit(const Input& g,int t,Tile& tile,const Head* heads,int* position) {
    const int tile_size=hybrid::tile_size;
    const int n=int(g.offset.size()-1);
    const int last=int(std::min(size_t(n),size_t(t+1)*tile_size));
    if (tile.capacity)
        tile.storage.reset(new std::byte[size_t(tile.capacity)*sizeof(Word)]);
    Word* keys=tile.capacity ? ::new (tile.storage.get()) Word[tile.capacity] : nullptr;
    int count=0;
    for (int u=t*tile_size;u<last;u+=heads[u].width) {
        int at=position[u];
        position[u]=count;
        while (at<g.offset[u+1]) {
            const auto dest=heads[g.columns[at]];
            keys[count++]=Word(dest.rank);
            at+=dest.width;
        }
    }
    tile.edge_count=count;
}
} // namespace detail

// Classify, orient, and emit directly from the original sorted symmetric CSR.
// The two head fields are adjacent so one query-side read yields both the
// global destination rank and the stride to its successor in the scalar row.
inline Pack pack(const Input& g,bool force_plain=false) {
    constexpr int tile_size=hybrid::tile_size;
    if (g.offset.empty() || g.offset.size()-1>size_t(std::numeric_limits<int>::max()) ||
        g.columns.size()>size_t(std::numeric_limits<int>::max()))
        throw std::overflow_error("native quotient requires signed 32-bit offsets");
    const int n=int(g.offset.size()-1), nt=n/tile_size+(n%tile_size!=0);
    Pack p;
    std::vector<detail::Tile> tiles(nt);
    std::unique_ptr<detail::Head[]> heads(new detail::Head[n]);
    std::unique_ptr<int[]> position(new int[n]);
    std::byte* keys=nullptr;
    int max_width=1;
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int t=0;t<nt;++t) {
            auto& tile=tiles[t];
            const int last=int(std::min(size_t(n),size_t(t+1)*tile_size));
            for (int u=t*tile_size;u<last;) {
                int end=u+1;
                while (end<last && hybrid::twins(g,end-1)) ++end;
                const int w=end-u;
                heads[u].width=w;
                ++tile.groups;
                tile.max_width=std::max(tile.max_width,w);
                const int external=degree(g,u)+1-w;
                tile.correction+=choose3(U64(w))+choose2(U64(w))*external;
                auto stop=g.columns.begin()+g.offset[u+1];
                const int first=int(std::lower_bound(g.columns.begin()+g.offset[u],stop,end)
                                    -g.columns.begin());
                position[u]=first;
                tile.capacity+=g.offset[u+1]-first;
                u=end;
            }
        }
        #pragma omp single
        {
            for (auto& tile:tiles) {
                tile.base=p.groups;
                p.groups+=tile.groups;
                p.correction+=tile.correction;
                max_width=std::max(max_width,tile.max_width);
            }
            p.word_bytes=p.groups<=65536 ? 2 : 4;
        }
        #pragma omp for schedule(static)
        for (int t=0;t<nt;++t) {
            int rank=tiles[t].base;
            const int last=int(std::min(size_t(n),size_t(t+1)*tile_size));
            for (int u=t*tile_size;u<last;u+=heads[u].width)
                heads[u].rank=rank++;
        }
        #pragma omp for schedule(static)
        for (int t=0;t<nt;++t) {
            if (p.word_bytes==2) detail::emit<uint16_t>(g,t,tiles[t],heads.get(),position.get());
            else detail::emit<uint32_t>(g,t,tiles[t],heads.get(),position.get());
        }
        #pragma omp single
        {
            for (auto& tile:tiles) {
                tile.edge_base=p.edges;
                p.edges+=tile.edge_count;
            }
            p.offset_bits=force_plain ? -1 : offset_bits_for(p.edges,max_width);
            const size_t prefix=size_t(p.groups)+1+(p.offset_bits<0 ? size_t(p.groups) : 0);
            p.data.bytes.reset(new std::byte[prefix*sizeof(int)+size_t(p.edges)*p.word_bytes]);
            auto* rows=::new (p.data.bytes.get()) uint32_t[prefix];
            rows[p.groups]=uint32_t(p.edges);
            keys=p.data.bytes.get()+prefix*sizeof(int);
            if (p.word_bytes==2) ::new (keys) uint16_t[p.edges];
            else ::new (keys) uint32_t[p.edges];
        }
        #pragma omp for schedule(static)
        for (int t=0;t<nt;++t) {
            const auto& tile=tiles[t];
            const int last=int(std::min(size_t(n),size_t(t+1)*tile_size));
            auto* rows=reinterpret_cast<uint32_t*>(p.data.bytes.get());
            for (int u=t*tile_size;u<last;u+=heads[u].width) {
                const auto h=heads[u];
                uint32_t row=uint32_t(tile.edge_base+position[u]);
                if (p.offset_bits>=0) row|=uint32_t(h.width-1)<<p.offset_bits;
                else rows[size_t(p.groups)+1+h.rank]=uint32_t(h.width);
                rows[h.rank]=row;
            }
            if (tile.edge_count)
                std::memcpy(keys+size_t(tile.edge_base)*p.word_bytes,tile.storage.get(),
                            size_t(tile.edge_count)*p.word_bytes);
        }
    }
    return p;
}
} // namespace native_offset
