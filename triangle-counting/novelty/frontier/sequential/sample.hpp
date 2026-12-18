// Seed-parameterized copy of the original estimator. verify.py checks equivalence.
inline Estimate sample_block(const Input& g, uint32_t seed) {
    const size_t m=g.columns.size(),samples=std::min<size_t>(512,m);
    if(!samples)return {};
    double hits=0,lift=0,idwork=0,degwork=0;
    std::mt19937 gen(seed);
    vector<unsigned> draws(2*samples);
    for(auto& draw:draws)draw=gen();
    #pragma omp parallel for reduction(+:hits,lift,idwork,degwork) schedule(static)
    for(size_t s=0;s<samples;++s) {
        size_t lo=s*m/samples,hi=(s+1)*m/samples;
        int j=int(lo+draws[2*s]%(hi-lo));
        int u=std::upper_bound(g.offset.begin(),g.offset.end(),j)-g.offset.begin()-1;
        int v=g.columns[j],du=degree(g,u);
        bool hit=redundant(g,u);
        hits+=hit;lift+=hit?std::min(du,512):0;
        int w=g.columns[g.offset[u]+draws[2*s+1]%du];
        idwork+=((v<u && u<w)||(w<u && u<v))?du/2.0:0;
        auto less=[&](int a,int b) {int da=degree(g,a),db=degree(g,b);return da<db||(da==db&&a<b);};
        degwork+=((less(v,u)&&less(u,w))||(less(w,u)&&less(u,v)))?du/2.0:0;
    }
    return {hits/samples,lift/samples,idwork/samples,degwork/samples};
}
