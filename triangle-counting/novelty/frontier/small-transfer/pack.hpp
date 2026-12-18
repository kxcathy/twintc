#pragma once

#include "../native-width/offset-kernel.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

unsigned long long gpu_small(const int* host, int q, int edges, int bits,
                             int word_bytes, Phases& phases);
unsigned long long gpu_small_weighted(const int* host, int q, int edges, Phases& phases);
double small_copy_trial(const int* host, std::size_t bytes, bool stream_ordered);

namespace small_transfer {
namespace detail {
struct Head {
    std::uint16_t width, local_rank;
    int start;
};

struct Tile {
    int classes=0, rank_base=0;
    int capacity=0, first_slot=0, edges=0, first_edge=0;
    int max_width=1;
    U64 correction=0;
};

template<class Word>
inline void emit(const Input& g, int tile_id, Tile* tiles, const Head* heads, std::uint32_t* rows, Word* dst) {
    constexpr int width = hybrid::tile_size;
    Tile& tile = tiles[tile_id];
    int count = 0;
    const int end = int(std::min(g.offset.size() - 1, size_t(tile_id + 1) * width));
    for (int a = tile_id * width; a < end; a += heads[a].width) {
        int cursor = heads[a].start;
        rows[tile.rank_base + heads[a].local_rank] = unsigned(count);
        while (cursor < g.offset[a + 1]) {
            const int b = g.columns[cursor];
            const auto h = heads[b];
            dst[tile.first_slot + count++] = Word(tiles[b / width].rank_base + h.local_rank);
            cursor += h.width;
        }
    }
    tile.edges = count;
}
}

// A tile's exact number of forward scalar entries bounds its future quotient
// edges, even if every destination has width one. This permits workers to
// emit directly into one arena before knowing the final packed row offsets.
inline native_offset::Pack pack(const Input& g) {
    constexpr int width = hybrid::tile_size;
    static_assert(width <= 65535);
    if (g.offset.empty() || g.offset.size()-1 > size_t(std::numeric_limits<int>::max()) ||
        g.columns.size() > size_t(std::numeric_limits<int>::max()))
        throw std::overflow_error("unsupported input CSR size");
    const int n = int(g.offset.size()-1);
    const int nt = n/width + (n%width != 0);
    std::unique_ptr<detail::Head[]> heads(new detail::Head[n]);
    std::vector<detail::Tile> tiles(nt);
    native_offset::Pack p;
    int max_width=1, capacity=0;
    std::uint32_t* rows=nullptr;
    std::byte* dst=nullptr;
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int t=0; t<nt; ++t) {
            auto& tile = tiles[t];
            const int last = int(std::min(size_t(n), size_t(t+1)*width));
            for (int u=t*width; u<last;) {
                int z=u+1;
                while (z<last && hybrid::twins(g,z-1)) ++z;
                const int w=z-u;
                const auto stop=g.columns.begin()+g.offset[u+1];
                const int first=int(std::lower_bound(g.columns.begin()+g.offset[u],stop,z)-g.columns.begin());
                heads[u]={std::uint16_t(w),std::uint16_t(tile.classes++),first};
                tile.capacity+=g.offset[u+1]-first;
                tile.max_width=std::max(tile.max_width,w);
                tile.correction+=choose3(U64(w))+choose2(U64(w))*(degree(g,u)+1-w);
                u=z;
            }
        }
        #pragma omp single
        {
            for (auto& tile:tiles) {
                tile.first_slot=capacity;
                capacity+=tile.capacity;
                tile.rank_base=p.groups;
                p.groups+=tile.classes;
                p.correction+=tile.correction;
                max_width=std::max(max_width,tile.max_width);
            }
            p.word_bytes=p.groups<=65536 ? 2 : 4;
            // A conservative pre-emission capacity test reserves an explicit
            // width table when required. The compact case later uses the
            // minimum offset width for the actual edge count.
            p.offset_bits=native_offset::offset_bits_for(capacity,max_width);
            const size_t header=size_t(p.groups)+1+(p.offset_bits<0 ? size_t(p.groups) : 0);
            p.data.bytes.reset(new std::byte[header*4+size_t(capacity)*p.word_bytes]);
            rows=::new (p.data.bytes.get()) std::uint32_t[header];
            dst=p.data.bytes.get()+header*4;
            if (p.word_bytes==2) ::new (dst) std::uint16_t[capacity];
            else ::new (dst) std::uint32_t[capacity];
        }
        #pragma omp for schedule(static)
        for (int t=0; t<nt; ++t) {
            if (p.word_bytes==2)
                detail::emit(g,t,tiles.data(),heads.get(),rows,reinterpret_cast<std::uint16_t*>(dst));
            else
                detail::emit(g,t,tiles.data(),heads.get(),rows,reinterpret_cast<std::uint32_t*>(dst));
        }
        #pragma omp single
        {
            // Leftward copies in ascending tile order cannot overwrite any
            // later tile's source. Upload only the compact prefix of the arena.
            for (auto& tile:tiles) {
                tile.first_edge=p.edges;
                if (tile.edges && tile.first_slot!=p.edges)
                    std::memmove(dst+size_t(p.edges)*p.word_bytes,
                                 dst+size_t(tile.first_slot)*p.word_bytes,
                                 size_t(tile.edges)*p.word_bytes);
                p.edges+=tile.edges;
            }
            if (p.offset_bits>=0) p.offset_bits=native_offset::offset_bits_for(p.edges,max_width);
            rows[p.groups]=unsigned(p.edges);
        }
        #pragma omp for schedule(static)
        for (int t=0; t<nt; ++t) {
            const auto& tile=tiles[t];
            const int last=int(std::min(size_t(n),size_t(t+1)*width));
            for (int u=t*width; u<last; u+=heads[u].width) {
                const auto h=heads[u];
                const int rank=tile.rank_base+h.local_rank;
                auto row=unsigned(tile.first_edge)+rows[rank];
                if (p.offset_bits>=0) row|=unsigned(h.width-1)<<p.offset_bits;
                else rows[size_t(p.groups)+1+rank]=h.width;
                rows[rank]=row;
            }
        }
    }
    return p;
}
} // namespace small_transfer
