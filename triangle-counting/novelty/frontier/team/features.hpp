#pragma once
namespace team {
struct Features {
    double adjacent, witness, id_work, degree_work;
};

inline uint32_t random_word(uint32_t counter) {
    counter+=0x9e3779b9u;
    counter=(counter^(counter>>16))*0x85ebca6bu;
    counter=(counter^(counter>>13))*0xc2b2ae35u;
    return counter^(counter>>16);
}

// Stratify by CSR arc offset. Conditional on the sampled source, l*(d-l)/d
// is the exact expectation of the old two-neighbor wedge sample. Full row
// ranking for short rows and a bounded hashed-pair approximation for long rows
// bound the work spent approximating the degree-order counterpart.
inline Features features(const Input& g) {
    const size_t arcs=g.columns.size();
    const size_t samples=std::min<size_t>(128,arcs);
    if(!samples)return {};
    double adjacent=0,witness=0,id=0,deg=0;
    #pragma omp parallel for reduction(+:adjacent,witness,id,deg) schedule(static)
    for(size_t k=0;k<samples;++k) {
        const size_t lo=k*arcs/samples,hi=(k+1)*arcs/samples;
        const int slot=lo+random_word(7919+17*k)%(hi-lo);
        const int u=std::upper_bound(g.offset.begin(),g.offset.end(),slot)-g.offset.begin()-1;
        const int first=g.offset[u],last=g.offset[u+1],d=last-first;
        bool hit=u>0 && consecutive_twins(g,u-1);
        adjacent+=hit;
        witness+=hit || redundant(g,u);
        const int left=std::lower_bound(g.columns.begin()+first,g.columns.begin()+last,u)-(g.columns.begin()+first);
        id+=double(left)*(d-left)/d;
        auto before=[&](int v){const int dv=degree(g,v);return dv<d || (dv==d && v<u);};
        if(d<=64) {
            int preceding=0;
            for(int i=first;i<last;++i)preceding+=before(g.columns[i]);
            deg+=double(preceding)*(d-preceding)/d;
        } else {
            // Eight deterministic hashed pairs approximating draws with replacement.
            int straddles=0;
            for(int t=0;t<8;++t){
                int a=first+random_word(9377+17*k+2*t)%d;
                int b=first+random_word(9377+17*k+2*t+1)%d;
                straddles+=before(g.columns[a])!=before(g.columns[b]);
            }
            deg+=d*straddles/16.;
        }
    }
    return {adjacent/samples,witness/samples,id/samples,deg/samples};
}
}
