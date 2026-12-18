#pragma once
#include "../hybrid/builder.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

unsigned long long gpu_native_width(const int*, int, int, int, int, Phases&);
unsigned long long gpu_native_gather(const int*, int, int, int, int, Phases&);
unsigned long long gpu_native_plain(const int*, int, int, int, int, Phases&);

namespace native_width {
struct Storage {
    std::unique_ptr<std::byte[]> bytes;
    int* get() const { return reinterpret_cast<int*>(bytes.get()); }
};
struct Pack {
    Storage data;
    int groups=0, edges=0, width_bits=0, word_bytes=0;
    U64 correction=0;
};
namespace detail {
struct Head {
    uint16_t width;
    uint16_t local_rank;
};
struct Tile {
    int groups=0, base=0, edge_base=0, max_width=1;
    U64 correction=0, external_mass=0;
};
inline int id_bits(int groups) {
    return groups<=1 ? 0 : 32-__builtin_clz(static_cast<unsigned>(groups-1));
}

// One owner for each row. Tile counts and their prefix are the only
// synchronization required after identifying native consecutive classes.
template<class Word,bool Plain>
inline void emit(const Input& g, const Head* heads, std::vector<Tile>& tiles, Pack& p) {
    constexpr int tile_size=hybrid::tile_size;
    const int n=int(g.offset.size()-1), nt=int(tiles.size());
    const unsigned mask=(1u<<p.width_bits)-1;
    const size_t prefix=2*size_t(p.groups)+1;
    std::vector<std::vector<Word>> rows(nt);
    std::unique_ptr<int[]> begin(new int[p.groups]);
    Word* destinations=nullptr;
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int t=0;t<nt;++t) {
            const auto& tile=tiles[t];
            auto& keys=rows[t];
            // A capacity hint from the external degrees already seen in
            // twin discovery. Exact emission remains independent of this estimate.
            const size_t estimate=size_t((tile.external_mass*double(p.groups)/n)*0.5);
            keys.reserve(std::max(estimate,size_t(tile.groups)));
            const int last=int(std::min(size_t(n),size_t(t+1)*tile_size));
            for (int u=t*tile_size;u<last;u+=heads[u].width) {
                begin[tile.base+heads[u].local_rank]=int(keys.size());
                auto stop=g.columns.begin()+g.offset[u+1];
                auto it=std::lower_bound(g.columns.begin()+g.offset[u],stop,u+heads[u].width);
                while (it!=stop) {
                    const int v=*it;
                    const auto h=heads[v];
                    const unsigned rank=unsigned(tiles[v/tile_size].base+h.local_rank);
                    if constexpr (Plain) keys.push_back(Word(rank));
                    else {
                        const unsigned tag=std::min(unsigned(h.width-1),mask);
                        keys.push_back(Word((rank<<p.width_bits)|tag));
                    }
                    it+=h.width;
                }
            }
        }
        #pragma omp single
        {
            for (int t=0;t<nt;++t) {
                tiles[t].edge_base=p.edges;
                p.edges+=int(rows[t].size());
            }
            // Individually typed areas, including distinct 16-bit objects
            // where two adjacent worker slices meet inside a 32-bit word.
            p.data.bytes.reset(new std::byte[prefix*sizeof(int)+size_t(p.edges)*sizeof(Word)]);
            auto offsets=::new (p.data.bytes.get()) int[prefix];
            offsets[p.groups]=p.edges;
            destinations=::new (p.data.bytes.get()+prefix*sizeof(int)) Word[p.edges];
        }
        #pragma omp for schedule(static)
        for (int t=0;t<nt;++t) {
            const auto& tile=tiles[t];
            int* off=p.data.get();
            int* widths=off+size_t(p.groups)+1;
            const int last=int(std::min(size_t(n),size_t(t+1)*tile_size));
            for (int u=t*tile_size;u<last;u+=heads[u].width) {
                const int rank=tile.base+heads[u].local_rank;
                off[rank]=begin[rank]+tile.edge_base;
                widths[rank]=heads[u].width;
            }
            std::copy(rows[t].begin(),rows[t].end(),destinations+tile.edge_base);
        }
    }
}
template<bool Plain>
inline Pack build(const Input& g, bool force32) {
    constexpr int tile_size=hybrid::tile_size;
    if (g.offset.empty() || g.offset.size()-1>size_t(std::numeric_limits<int>::max()) ||
        g.columns.size()>size_t(std::numeric_limits<int>::max()))
        throw std::overflow_error("native quotient requires signed 32-bit offsets");
    const int n=int(g.offset.size()-1);
    const int nt=n/tile_size+(n%tile_size!=0);
    Pack p;
    std::vector<detail::Tile> tiles(nt);
    std::unique_ptr<detail::Head[]> heads(new detail::Head[n]);
    #pragma omp parallel for schedule(static)
    for (int t=0;t<nt;++t) {
        auto& tile=tiles[t];
        const int last=int(std::min(size_t(n),size_t(t+1)*tile_size));
        for (int u=t*tile_size;u<last;) {
            int end=u+1;
            while (end<last && hybrid::twins(g,end-1)) ++end;
            const int w=end-u;
            heads[u]={uint16_t(w),uint16_t(tile.groups++)};
            tile.max_width=std::max(tile.max_width,w);
            const U64 external=degree(g,u)+1-w;
            tile.external_mass+=external;
            tile.correction+=choose3(U64(w))+choose2(U64(w))*external;
            u=end;
        }
    }
    int max_width=1;
    for (auto& tile:tiles) {
        tile.base=p.groups;
        p.groups+=tile.groups;
        p.correction+=tile.correction;
        max_width=std::max(max_width,tile.max_width);
    }
    const int used=detail::id_bits(p.groups);
    const int half_spare=16-used;
    const bool narrow=!force32 && half_spare>=0 &&
        (Plain || half_spare>=2 || unsigned(max_width)<=(1u<<half_spare));
    p.word_bytes=narrow ? 2 : 4;
    p.width_bits=Plain ? 0 : std::min(10,p.word_bytes*8-used);
    if (narrow) detail::emit<uint16_t,Plain>(g,heads.get(),tiles,p);
    else detail::emit<uint32_t,Plain>(g,heads.get(),tiles,p);
    return p;
}
} // namespace detail

inline Pack pack(const Input& g, bool force32=false) {
    return detail::build<false>(g,force32);
}
inline Pack pack_plain(const Input& g) {
    return detail::build<true>(g,false);
}
} // namespace native_width
