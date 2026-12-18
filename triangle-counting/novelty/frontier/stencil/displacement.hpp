#pragma once
#include <array>
#include <map>

// Count the edges of a triangle by their positive label differences. Each
// triangle with at least one unencoded edge is charged to exactly one such edge.
namespace displacement {
constexpr int max_width=32;
struct Dictionary {
    std::vector<int> offsets;
    struct Triple {int left,outer,right;};
    std::vector<Triple> triples;
    int matched=0, samples=0;
};

inline Dictionary sample(const Input& g) {
    const int n=int(g.offset.size())-1;
    const int samples=std::min(32,n);
    Dictionary d;d.samples=samples;
    std::map<std::vector<int>,int> patterns;
    for(int i=0;i<samples;++i) {
        int u=int((2ULL*i+1)*n/(2*samples));
        auto e=g.columns.begin()+g.offset[u+1];
        auto j=std::upper_bound(g.columns.begin()+g.offset[u],e,u);
        if(e-j<2 || e-j>max_width) continue;
        std::vector<int> pattern;pattern.reserve(e-j);
        for(;j!=e;++j)pattern.push_back(*j-u);
        auto count=++patterns[pattern];
        if(count>d.matched){d.matched=count;d.offsets=pattern;}
    }
    const int k=d.offsets.size();
    for(int a=0;a<k;++a)for(int t=a+1;t<k;++t) {
        int c=d.offsets[t]-d.offsets[a];
        auto pos=std::lower_bound(d.offsets.begin(),d.offsets.end(),c);
        if(pos!=d.offsets.end() && *pos==c)d.triples.push_back({a,t,int(pos-d.offsets.begin())});
    }
    return d;
}

inline U64 edge_residual(const Input& g,const std::vector<int>& d,int x,int y) {
    int i=g.offset[x],ei=g.offset[x+1],j=g.offset[y],ej=g.offset[y+1];U64 sum=0;
    auto encoded=[&](int delta){return std::binary_search(d.begin(),d.end(),delta);};
    while(i<ei && j<ej) {
        int a=g.columns[i],b=g.columns[j];
        if(a<b){++i;continue;}
        if(a>b){++j;continue;}
        const int z=a;
        if(x<z && z<y) ++sum;
        else if(z>y) sum+=encoded(z-x);
        else if(z<x) sum+=encoded(y-z) && encoded(x-z);
        ++i;++j;
    }
    return sum;
}

// Each worker owns a range of source words. Zero padding at both the logical
// end and physical end of each plane makes arbitrary shifts safe.
inline U64 count(const Input& g,const Dictionary& d) {
    const int n=int(g.offset.size())-1,k=d.offsets.size();
    const int words=int((uint64_t(n)+63)/64);
    const size_t stride=size_t(words)+1;
    std::vector<uint64_t> plane(d.triples.empty()?0:k*stride);
    U64 total=0;
    #pragma omp parallel reduction(+:total)
    {
        std::vector<std::pair<int,int>> residual;
        #pragma omp for schedule(static)
        for(int b=0;b<words;++b){
            std::array<uint64_t,max_width> bits{};
            uint64_t full=0;
            const int start=b*64,stop=int(std::min<uint64_t>(n,uint64_t(start)+64));
            for(int u=start;u<stop;++u) {
                const int lo=g.offset[u],hi=g.offset[u+1],candidate=hi-k;
                const uint64_t flag=uint64_t(1)<<(u-start);
                if(k && candidate>=lo && (candidate==lo || g.columns[candidate-1]<u+1)) {
                    unsigned different=0;
                    for(int j=0;j<k;++j)different|=unsigned((g.columns[candidate+j]-u)^d.offsets[j]);
                    if(!different){full|=flag;continue;}
                }
                int j=std::upper_bound(g.columns.begin()+lo,g.columns.begin()+hi,u)-g.columns.begin();
                int a=0;
                for(;j<hi;++j){
                    int v=g.columns[j],delta=v-u;
                    while(a<k && d.offsets[a]<delta)++a;
                    if(a<k && d.offsets[a]==delta){bits[a]|=flag;++a;}
                    else residual.emplace_back(u,v);
                }
            }
            if(!d.triples.empty())
                for(int j=0;j<k;++j)plane[size_t(j)*stride+b]=bits[j]|full;
        }
        // Source and target words live in different blocks; use the barrier
        // above before reading them. Split by word so small dictionaries scale.
        #pragma omp for schedule(static)
        for(int b=0;b<words;++b){
            for(auto t:d.triples){
                auto mask=plane[size_t(t.left)*stride+b]&plane[size_t(t.outer)*stride+b];
                if(!mask)continue;
                const int delta=d.offsets[t.left],off=b+(delta>>6),shift=delta&63;
                if(off>=words)continue;
                const uint64_t* right=plane.data()+size_t(t.right)*stride+off;
                uint64_t aligned=right[0]>>shift;
                if(shift)aligned|=right[1]<<(64-shift);
                total+=__builtin_popcountll(mask&aligned);
            }
        }
        for(const auto& edge:residual)total+=edge_residual(g,d.offsets,edge.first,edge.second);
    }
    return total;
}
inline U64 policy(const Input& g) {
    const size_t n=g.offset.size()-1;
    if(n<=1024)return compact_direct::degree_count(g);
    const auto x=team::features(g);
    auto p=team::priced_plan(g,x,omp_get_max_threads());
    if(p==team::Plan::degree)return compact_direct::degree_count(g);
    if(p!=team::Plan::id)return team::execute(g,p);
    if(g.columns.size()<=64ULL*n) {
        auto d=sample(g);
        if(d.samples && 3*d.matched>=d.samples)
            return count(g,d);
    }
    if(g.columns.size()<4ULL*n && x.degree_work<=2.)return fused_count<false>(g);
    return suffix_view::count<true>(g);
}
}
