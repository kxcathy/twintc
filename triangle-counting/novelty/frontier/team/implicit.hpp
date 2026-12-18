#pragma once
// Include ../runs/policy.cpp first. All arrays use original input IDs.
struct RunIndex {
    vector<int> weight, first;
    explicit RunIndex(const Input& g):weight(g.offset.size()-1),first(weight.size()){
        const int n=weight.size();
        vector<unsigned char> head(n);
        #pragma omp parallel for schedule(static)
        for(int u=0;u<n;++u) head[u]=!u || !consecutive_twins(g,u-1);
        #pragma omp parallel for schedule(static)
        for(int u=0;u<n;++u) {
            if(!head[u]) continue;
            int last=u+1;
            while(last<n && !head[last]) ++last;
            weight[u]=last-u;
            first[u]=std::lower_bound(g.columns.begin()+g.offset[u],g.columns.begin()+g.offset[u+1],last)-g.columns.begin();
        }
    }
};

template<bool original_destinations>
U64 run_implicit_indexed(const Input& g,const RunIndex& q) {
    const int n=q.weight.size();
    U64 total=0;
    #pragma omp parallel reduction(+:total)
    {
        vector<int> marks(n);
        #pragma omp for schedule(dynamic,128)
        for(int u=0;u<n;++u) {
            int w=q.weight[u];
            if(!w) continue;
            const int hi=g.offset[u+1];
            total+=choose3(w)+choose2(w)*(degree(g,u)+1-w);
            int lo=q.first[u];
            if(lo==hi)continue;
            int v=g.columns[lo];
            if(lo+q.weight[v]==hi)continue;
            for(int i=lo;i<hi;) {
                v=g.columns[i];int vw=q.weight[v];
                if constexpr(original_destinations) std::fill_n(marks.begin()+v,vw,1);
                else marks[v]=vw;
                i+=vw;
            }
            U64 count=0;
            const int limit=g.columns[hi-1];
            for(int i=lo;i<hi;) {
                v=g.columns[i];int vw=q.weight[v];
                if(i+vw==hi)break;
                U64 common=0;
                for(int j=q.first[v],last=g.offset[v+1];j<last;) {
                    int x=g.columns[j];if(x>limit)break;
                    common+=marks[x];
                    if constexpr(original_destinations) ++j;
                    else j+=q.weight[x];
                }
                count+=U64(vw)*common;
                i+=vw;
            }
            total+=U64(w)*count;
            for(int i=lo;i<hi;) {
                v=g.columns[i];int vw=q.weight[v];
                if constexpr(original_destinations) std::fill_n(marks.begin()+v,vw,0);
                else marks[v]=0;
                i+=vw;
            }
        }
    }
    return total;
}

// Materialize only forward class heads. Original degree upper bounds its reservation.
U64 run_forward_indexed(const Input& g,const RunIndex& q) {
    const int n=q.weight.size();
    vector<int> start(n+1),end(n);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) start[u+1]=q.weight[u]?g.offset[u+1]-q.first[u]:0;
    std::partial_sum(start.begin(),start.end(),start.begin());
    std::unique_ptr<int[]> dst(new int[start[n]]);
    U64 total=0;
    #pragma omp parallel for reduction(+:total) schedule(static)
    for(int u=0;u<n;++u) {
        int w=q.weight[u];
        if(!w) continue;
        total+=choose3(w)+choose2(w)*(degree(g,u)+1-w);
        int wr=start[u];
        for(int j=q.first[u],last=g.offset[u+1];j<last;) {
            int v=g.columns[j];dst[wr++]=v;j+=q.weight[v];
        }
        end[u]=wr;
    }
    #pragma omp parallel reduction(+:total)
    {
        vector<int> marks(n);
        #pragma omp for schedule(dynamic,128)
        for(int u=0;u<n;++u) {
            const int lo=start[u],hi=end[u];
            if(hi-lo<2) continue;
            for(int i=lo+1;i<hi;++i) {int v=dst[i];marks[v]=q.weight[v];}
            U64 acc=0;
            for(int i=lo;i+1<hi;++i){
                int v=dst[i];U64 sum=0;
                for(int j=start[v];j<end[v];++j)sum+=marks[dst[j]];
                acc+=q.weight[v]*sum;
            }
            total+=q.weight[u]*acc;
            for(int i=lo+1;i<hi;++i)marks[dst[i]]=0;
        }
    }
    return total;
}

template<bool original_destinations>
U64 run_implicit(const Input& g){return run_implicit_indexed<original_destinations>(g,RunIndex(g));}

inline U64 run_forward(const Input& g){return run_forward_indexed(g,RunIndex(g));}
