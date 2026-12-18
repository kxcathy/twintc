#pragma once
struct Geometry {
    double spread=0,tail=0,adjacent=0;
};
// Independently stratify a second sample. Span estimates how much of the ID
// space a middle-class row covers. A high observed degree exposes warp tails.
inline Geometry geometry(const Input& g){
    const int n=int(g.offset.size())-1,m=int(g.columns.size()),k=std::min(128,m);
    double spread=0,adjacent=0;int maximum=0;
    #pragma omp parallel for reduction(+:spread,adjacent) reduction(max:maximum) schedule(static)
    for(int i=0;i<k;++i){
        int left=int(int64_t(i)*m/k),right=int(int64_t(i+1)*m/k);
        int arc=left+team::random_word(1471+313*i)%(right-left);
        int u=std::upper_bound(g.offset.begin(),g.offset.end(),arc)-g.offset.begin()-1;
        int lo=g.offset[u],end=g.offset[u+1];
        spread+=double(g.columns[end-1]-g.columns[lo])/n;
        maximum=std::max(maximum,end-lo);
        adjacent+=u>0 && hybrid::twins(g,u-1);
    }
    return k?Geometry{spread/k,double(maximum),adjacent/k}:Geometry{};
}
