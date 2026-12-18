#include "batch.cpp"

// Elect one immutable reference per direct-address bucket. Every complete
// closed-row class either matches the reference or is wholly sent to repair.
Classes elect_classes(const Input& g) {
    const int n=int(g.offset.size())-1;
    Classes c{vector<int>(n),vector<int>(n),vector<int>(n,-1)};
    int cap=1;while(cap<n)cap*=2;
    std::unique_ptr<std::atomic<int>[]> slot(new std::atomic<int>[cap]);
    vector<int> self(n);vector<Bounds> bounds(n);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<cap;++i)slot[i].store(-1,std::memory_order_relaxed);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        const int lo=g.offset[u],hi=g.offset[u+1];
        self[u]=std::lower_bound(g.columns.begin()+lo,g.columns.begin()+hi,u)-(g.columns.begin()+lo);
        bounds[u]=lo==hi?Bounds{u,u}:Bounds{std::min(u,g.columns[lo]),std::max(u,g.columns[hi-1])};
    }
    vector<vector<int>> spills(omp_get_max_threads());
    #pragma omp parallel
    {
        auto& spill=spills[omp_get_thread_num()];
        #pragma omp for schedule(static)
        for(int u=0;u<n;++u) {
            const auto b=bounds[u];
            int mid=closed_at(g,self,u,degree(g,u)/2);
            auto key=mix((U64(b.minimum)<<32)|unsigned(b.maximum))^mix((U64(mid)<<32)|unsigned(degree(g,u)));
            auto& cell=slot[key&(cap-1)];
            int v=cell.load(std::memory_order_relaxed);
            if(v<0 && cell.compare_exchange_strong(v,u,std::memory_order_relaxed)) v=u;
            if(v==u || (degree(g,u)==degree(g,v) && b.minimum==bounds[v].minimum && b.maximum==bounds[v].maximum && equal_closed(g,self,u,v)))
                c.representative[u]=v;
            else { c.representative[u]=u;spill.push_back(u); }
        }
    }
    vector<int> residual;
    for(auto& piece:spills)residual.insert(residual.end(),piece.begin(),piece.end());
    repair_flags(g,self,bounds,residual,c,false);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u)c.sizes[u]=c.representative[u]==u;
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        int v=c.representative[u];
        if(v!=u){
            #pragma omp atomic update
            ++c.sizes[v];
        }
    }
    return c;
}

// For adjacent consecutive vertices in the stable signature bucket order,
// equality identifies a run. Keep only one row per run, then restore missing
// equivalences from those representatives in buckets that had a failed link.
Classes chain_classes(const Input& g) {
    int n=int(g.offset.size())-1,cap=1;
    while(cap<n)cap*=2;
    Classes c{vector<int>(n),vector<int>(n),vector<int>(n,-1)};
    vector<int> prev(n),self(n),key(n),last(cap,-1);vector<Bounds> bounds(n);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        int lo=g.offset[u],hi=g.offset[u+1];
        self[u]=std::lower_bound(g.columns.begin()+lo,g.columns.begin()+hi,u)-(g.columns.begin()+lo);
        bounds[u]=lo==hi?Bounds{u,u}:Bounds{std::min(u,g.columns[lo]),std::max(u,g.columns[hi-1])};
        auto b=bounds[u];int mid=closed_at(g,self,u,degree(g,u)/2);
        key[u]=(mix((U64(b.minimum)<<32)|unsigned(b.maximum))^mix((U64(mid)<<32)|unsigned(degree(g,u))))&(cap-1);
    }
    for(int u=0;u<n;++u) {prev[u]=last[key[u]];last[key[u]]=u;}
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        const int v=prev[u];
        if(v>=0 && bounds[u].minimum==bounds[v].minimum && bounds[u].maximum==bounds[v].maximum && equal_closed(g,self,u,v)) c.representative[u]=v;
        else c.representative[u]=u;
    }
    vector<int> roots(cap,-1),residual;
    for(int u=0;u<n;++u) {
        int a=c.representative[u];
        if(a!=u) {c.representative[u]=c.representative[a];continue;}
        int& first=roots[key[u]];
        if(first==-1)first=u;
        else {
            if(first>=0)residual.push_back(first);
            first=-2;
            residual.push_back(u);
        }
    }
    repair_flags(g,self,bounds,residual,c,false);
    // Resolve each local run through its (possibly merged) old representative.
    // Snapshotting the map avoids concurrent read/write accesses to root slots.
    auto local=c.representative;
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u)c.representative[u]=local[local[u]];
    for(int u=0;u<n;++u)++c.sizes[c.representative[u]];
    return c;
}
