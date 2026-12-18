#pragma once
#include "../hybrid/builder.hpp"
#include <array>
#include <limits>

// The packed device layout matches the previous GPU API exactly. Only the
// lifetime of host work arrays and the provision of native representative IDs
// change. These arrays let the decision traverse the original representative
// rows of a sparse set of exceptional classes with constant work per class edge.
namespace placement {
struct NativeHead { int width, rank; };
struct Pack : hybrid::Packed {
    std::unique_ptr<NativeHead[]> heads;
    std::unique_ptr<int[]> owner;
    std::vector<int> tile_base;
};
struct Part {
    int groups=0, first_edge=0;
    U64 correction=0;
    std::vector<int> dst;
};
inline Pack pack(const Input& g) {
    constexpr int tile=hybrid::tile_size;
    int n=int(g.offset.size())-1, nt=(n+tile-1)/tile;
    Pack p;
    p.heads.reset(new NativeHead[n]);
    p.tile_base.resize(nt);
    std::unique_ptr<int[]> begin(new int[n]);
    std::vector<Part> parts(nt);
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for(int t=0;t<nt;++t) {
            int last=std::min(n,(t+1)*tile);
            auto& part=parts[t];
            for(int a=t*tile;a<last;) {
                int z=a+1;
                while(z<last && hybrid::twins(g,z-1)) ++z;
                int w=z-a;
                p.heads[a]={w,part.groups++};
                part.correction+=choose3(U64(w))+choose2(U64(w))*(degree(g,a)+1-w);
                a=z;
            }
        }
        #pragma omp single
        {
            for(int t=0;t<nt;++t) {
                p.tile_base[t]=p.groups; p.groups+=parts[t].groups;
                p.correction+=parts[t].correction;
            }
            p.owner.reset(new int[p.groups]);
        }
        #pragma omp for schedule(static)
        for(int t=0;t<nt;++t) {
            int last=std::min(n,(t+1)*tile),rank=p.tile_base[t];
            auto& dst=parts[t].dst;
            dst.reserve(std::max(8,parts[t].groups*6));
            for(int a=t*tile;a<last;a+=p.heads[a].width) {
                p.owner[rank++]=a;
                begin[a]=int(dst.size());
                auto row=g.columns.begin()+g.offset[a], end=g.columns.begin()+g.offset[a+1];
                for(auto it=std::lower_bound(row,end,a+p.heads[a].width);it!=end;) {
                    int b=*it;
                    dst.push_back(p.tile_base[b/tile]+p.heads[b].rank);
                    it+=p.heads[b].width;
                }
            }
        }
        #pragma omp single
        {
            for(auto& v:parts) {v.first_edge=p.edges;p.edges+=int(v.dst.size());}
            p.data.reset(new int[2*size_t(p.groups)+1+p.edges]);
            p.data[p.groups]=p.edges;
        }
        #pragma omp for schedule(static)
        for(int t=0;t<nt;++t) {
            auto& part=parts[t];
            for(int i=p.tile_base[t];i<p.tile_base[t]+part.groups;++i) {
                int a=p.owner[i];
                p.data[i]=begin[a]+part.first_edge;
                p.data[p.groups+1+i]=p.heads[a].width;
            }
            std::copy(part.dst.begin(),part.dst.end(),p.data.get()+2*size_t(p.groups)+1+part.first_edge);
        }
    }
    return p;
}

enum class CensusMode { automatic,gather,correction };
struct Census {
    U64 visits=0, wedges=0,exception_mass=0;
    int max_forward=0,modal_width=1;
    bool used_correction=false;
};

inline U64 explicit_visits(const Pack& p) {
    const int* row=p.data.get(),*dst=row+2*size_t(p.groups)+1;
    U64 visits=0;
    #pragma omp parallel for reduction(+:visits) schedule(static)
    for(int i=0;i<p.groups;++i)
        for(int k=row[i];k+1<row[i+1];++k) {
            int v=dst[k];visits+=row[v+1]-row[v];
        }
    return visits;
}

// Exact adjustment to an assumed common width. All rows that differ from s
// contribute a signed correction. The native full rows of their owners provide
// both incoming and outgoing quotient neighbors without constructing reverse CSR.
inline U64 corrected_visits(const Input& g,const Pack& p,int s) {
    const int* row=p.data.get(),*weight=row+p.groups+1,*dst=weight+p.groups;
    __int128 numerator=0;
    U64 last_discount=0;
    #pragma omp parallel for reduction(+:numerator,last_discount) schedule(static)
    for(int i=0;i<p.groups;++i) {
        const int a=p.owner[i],f=row[i+1]-row[i],w=weight[i];
        const int external=degree(g,a)+1-w;
        numerator+=__int128(f)*(external-static_cast<long long>(s)*f);
        if(f) {
            int last=dst[row[i+1]-1];
            last_discount+=row[last+1]-row[last];
        }
        if(w==s)continue;
        U64 neighbor_degrees=0;
        int end=g.offset[a+1];
        for(int j=g.offset[a];j<end;) {
            int v=g.columns[j];
            if(v>a && v<a+w) { j+=w-1;continue; }
            const auto h=p.heads[v];
            int rank=p.tile_base[v/hybrid::tile_size]+h.rank;
            neighbor_degrees+=row[rank+1]-row[rank];
            j+=h.width;
        }
        numerator-=__int128(w-s)*neighbor_degrees;
    }
    return U64(numerator/s)-last_discount;
}

inline Census census(const Input& g,const Pack& p,CensusMode mode=CensusMode::automatic) {
    Census c;
    const int* row=p.data.get(),*w=row+p.groups+1;
    // Per-worker histograms avoid atomics on common class widths.
    constexpr int slots=hybrid::tile_size+1;
    std::vector<std::array<U64,slots>> hist(omp_get_max_threads());
    U64 wedges=0,mass=0;
    int max_forward=0;
    #pragma omp parallel reduction(+:wedges,mass) reduction(max:max_forward)
    {
        auto& mine=hist[omp_get_thread_num()];
        #pragma omp for schedule(static)
        for(int i=0;i<p.groups;++i) {
            int f=row[i+1]-row[i];
            U64 d=degree(g,p.owner[i])+1-w[i];
            mine[w[i]]+=d;mass+=d;
            wedges+=choose2(U64(f));
            max_forward=std::max(max_forward,f);
        }
    }
    std::array<U64,slots> combined{};
    for(const auto& h:hist)
        for(int j=1;j<slots;++j) combined[j]+=h[j];
    c.modal_width=std::max_element(combined.begin()+1,combined.end())-combined.begin();
    c.exception_mass=mass-combined[c.modal_width];
    c.wedges=wedges;c.max_forward=max_forward;
    // The mass bound counts scalar neighbors; each visited quotient neighbor costs
    // at least one. Gathering has one read of each non-final forward destination.
    c.used_correction=mode==CensusMode::correction ||
        (mode==CensusMode::automatic && 2*c.exception_mass<=U64(p.edges));
    c.visits=c.used_correction?corrected_visits(g,p,c.modal_width):explicit_visits(p);
    return c;
}

inline U64 cpu_residual(const Pack& p) {
    const int* row=p.data.get(),*weights=row+p.groups+1,*dest=weights+p.groups;
    U64 count=0;
    #pragma omp parallel reduction(+:count)
    {
        std::vector<int> marked(p.groups,-1);
        #pragma omp for schedule(dynamic,64)
        for(int i=0;i<p.groups;++i) {
            U64 local=0;
            for(int t=row[i];t<row[i+1];++t)marked[dest[t]]=i;
            for(int t=row[i];t+1<row[i+1];++t) {
                int v=dest[t];U64 matches=0;
                for(int k=row[v];k<row[v+1];++k)
                    if(marked[dest[k]]==i)matches+=weights[dest[k]];
                local+=U64(weights[v])*matches;
            }
            count+=U64(weights[i])*local;
        }
    }
    return count;
}
}
