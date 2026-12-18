// Factorial control: preserve the production loop and isolate two materialization choices.
template<bool original_degree, bool tight=false, bool pair_edges=false>
U64 factorial_count(const Input& g,Classes& c) {
    int n=c.sizes.size();
    vector<int> reps; reps.reserve(n);
    for(int u=0;u<n;++u) if(c.representative[u]==u) {
        c.id[u]=int(reps.size());reps.push_back(u);
    }
    const int q=int(reps.size());
    vector<int> offset(q+1),end(q),weights(q);vector<U64> rank(n);
    U64 constant=0;
    #pragma omp parallel for reduction(+:constant) schedule(dynamic,128)
    for(int a=0;a<q;++a) {
        int u=reps[a],d=degree(g,u),w=c.sizes[u];
        weights[a]=w;
        const int external=d+1-w;
        constant+=choose3(w);
        if constexpr(!pair_edges)constant+=choose2(w)*U64(external);
        int slots=external;
        if constexpr(!original_degree) {
            slots=0;
            for(int j=g.offset[u];j<g.offset[u+1];++j) slots+=c.id[g.columns[j]]>=0;
        }
        offset[a+1]=slots;
        rank[u]=(U64(original_degree?d:slots)<<32)+unsigned(a)+1;
    }
    if constexpr(tight) {
        #pragma omp parallel for schedule(dynamic,128)
        for(int a=0;a<q;++a) {
            int u=reps[a],forward=0;
            for(int j=g.offset[u];j<g.offset[u+1];++j)forward+=rank[g.columns[j]]>rank[u];
            offset[a+1]=forward;
        }
    }
    std::partial_sum(offset.begin(),offset.end(),offset.begin());
    std::unique_ptr<int[]> dst(new int[offset.back()]);
    #pragma omp parallel for reduction(+:constant) schedule(dynamic,128)
    for(int a=0;a<q;++a) {
        int u=reps[a],w=offset[a];
        for(int j=g.offset[u];j<g.offset[u+1];++j) {
            int v=g.columns[j];
            if(rank[v]>rank[u]) {
                int b=c.id[v];dst[w++]=b;
                if constexpr(pair_edges) {
                    U64 x=weights[a],y=weights[b];
                    constant+=choose2(x)*y+x*choose2(y);
                }
            }
        }
        end[a]=w;
    }
    U64 triples=0;
    #pragma omp parallel reduction(+:triples)
    {
        vector<int> mark(q);
        #pragma omp for schedule(dynamic,64)
        for(int a=0;a<q;++a) {
            int b=offset[a],e=end[a];if(e-b<2)continue;
            for(int i=b;i<e;++i)mark[dst[i]]=weights[dst[i]];
            U64 sum=0;
            for(int i=b;i<e;++i) {
                int v=dst[i];U64 z=0;
                for(int j=offset[v];j<end[v];++j)z+=mark[dst[j]];
                sum+=U64(weights[v])*z;
            }
            triples+=U64(weights[a])*sum;
            for(int i=b;i<e;++i)mark[dst[i]]=0;
        }
    }
    return triples+constant;
}
