#pragma once
// Include runs/policy.cpp for Input and U64. Rows are simple, symmetric, and sorted.
namespace suffix_view {
inline int forward_begin(const Input& g,int u) {
    return std::lower_bound(g.columns.begin()+g.offset[u],g.columns.begin()+g.offset[u+1],u)
        -g.columns.begin();
}

template<bool reuse>
U64 count(const Input& g) {
    const int n=int(g.offset.size())-1;
    std::vector<int> start(n);
    U64 triangles=0;
    #pragma omp parallel reduction(+:triangles)
    {
        std::vector<unsigned char> marked(n);
        #pragma omp for schedule(static)
        for(int u=0;u<n;++u) start[u]=forward_begin(g,u);
        // A block carries one successor's answer. The last row always starts afresh.
        constexpr int chunk=128;
        #pragma omp for schedule(dynamic,1)
        for(int b=0;b<(n+chunk-1)/chunk;++b) {
            int end=std::min(n,b*chunk+chunk);
            U64 next=0;
            for(int u=end-1;u>=b*chunk;--u) {
                int lo=start[u],hi=g.offset[u+1];
                if(hi-lo<2) {next=0;continue;}
                if constexpr(reuse) {
                    if(u+1<end) {
                        int connected=g.columns[lo]==u+1;
                        int tail=lo+connected,other=start[u+1];
                        if(hi-tail==g.offset[u+2]-other &&
                           g.columns[hi-1]==g.columns[g.offset[u+2]-1] &&
                           std::equal(g.columns.begin()+tail,g.columns.begin()+hi,
                                      g.columns.begin()+other)) {
                            if(connected) next+=hi-tail;
                            triangles+=next;
                            continue;
                        }
                    }
                }
                const int maxid=g.columns[hi-1];
                for(int i=lo+1;i<hi;++i) marked[g.columns[i]]=1;
                U64 count=0;
                for(int i=lo;i<hi-1;++i) {
                    int v=g.columns[i],j=start[v],limit=g.offset[v+1];
                    if(j==limit || g.columns[j]>maxid)continue;
                    if(limit-j>4LL*(hi-i)) {
                        for(int k=i+1;k<hi && j<limit;++k) {
                            int x=g.columns[k];
                            j=std::lower_bound(g.columns.begin()+j,g.columns.begin()+limit,x)-g.columns.begin();
                            if(j<limit && g.columns[j]==x){++j;++count;}
                        }
                    } else {
                        for(;j<limit;++j)count+=marked[g.columns[j]];
                    }
                }
                for(int i=lo+1;i<hi;++i)marked[g.columns[i]]=0;
                next=count;triangles+=next;
            }
        }
    }
    return triangles;
}
}
