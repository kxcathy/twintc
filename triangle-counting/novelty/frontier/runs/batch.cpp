#include "owner.cpp"

template<class Begin, class End>
U64 batch_rows(int n,const int* columns,const Begin& begin,const End& end,int width=32) {
    U64 total=0;
    #pragma omp parallel reduction(+:total)
    {
        vector<uint32_t> masks(n);
        vector<int> touched;
        #pragma omp for schedule(dynamic,1)
        for(int b=0;b<(n+width-1)/width;++b) {
            int lo=b*width,hi=std::min(n,lo+width);
            touched.clear();
            for(int u=lo;u<hi;++u) {
                if(end(u)-begin(u)<2)continue;
                const uint32_t flag=uint32_t(1)<<(u-lo);
                for(int j=begin(u);j<end(u);++j) {
                    int v=columns[j];
                    if(!masks[v])touched.push_back(v);
                    masks[v]|=flag;
                }
            }
            for(int v:touched) {
                auto mask=masks[v];
                for(int j=begin(v);j<end(v);++j)
                    total+=__builtin_popcount(mask&masks[columns[j]]);
            }
            for(int v:touched)masks[v]=0;
        }
    }
    return total;
}

U64 batched(const Input& g,bool degree_rank,bool backwards) {
    int n=int(g.offset.size())-1;
    if(degree_rank) {
        auto f=direct_forward(g);
        return batch_rows(n,f.dst.data(),[&](int u){return f.off[u];},[&](int u){return f.off[u+1];});
    }
    vector<int> mid(n);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u)mid[u]=std::lower_bound(g.columns.begin()+g.offset[u],
                             g.columns.begin()+g.offset[u+1],u)-g.columns.begin();
    return batch_rows(n,g.columns.data(),[&](int u){return backwards?g.offset[u]:mid[u];},
                       [&](int u){return backwards?mid[u]:g.offset[u+1];});
}
