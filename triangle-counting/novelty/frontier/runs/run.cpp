#include "repair-kernel.hpp"
#include <memory>

struct IntervalPartition {
    vector<int> owner_index, start;
};

// For consecutive IDs the open rows of true twins differ only at the slot
// occupied by the other endpoint. All preceding and following entries agree.
bool consecutive_twins(const Input& g,int a) {
    int b=a+1, d=degree(g,a);
    if(d==0 || degree(g,b)!=d) return false;
    const int* x=g.columns.data()+g.offset[a];
    const int* y=g.columns.data()+g.offset[b];
    if((x[0]!=y[0] && (x[0]!=b || y[0]!=a)) ||
       (x[d-1]!=y[d-1] && (x[d-1]!=b || y[d-1]!=a))) return false;
    const int k=std::lower_bound(x,x+d,b)-x;
    return k<d && x[k]==b && y[k]==a &&
           std::equal(x,x+k,y) && std::equal(x+k+1,x+d,y+k+1);
}

IntervalPartition intervals(const Input& g) {
    const int n=int(g.offset.size())-1;
    IntervalPartition part{vector<int>(n),{}};
    #pragma omp parallel for schedule(static)
    for(int u=1;u<n;++u) part.owner_index[u]=!consecutive_twins(g,u-1);
    std::partial_sum(part.owner_index.begin(),part.owner_index.end(),part.owner_index.begin());
    part.start.resize(n?part.owner_index.back()+2:1);
    for(int u=0;u<n;++u) if(!u || part.owner_index[u]!=part.owner_index[u-1])
        part.start[part.owner_index[u]]=u;
    part.start.back()=n;
    return part;
}

struct Rows {
    vector<int> begin,end,dst,weights;
    U64 correction=0;
};

template<bool skip>
Rows make_rows(const Input& g,const IntervalPartition& p) {
    const int q=int(p.start.size())-1;
    Rows f{vector<int>(q+1),vector<int>(q),{},vector<int>(q),0};
    U64 corr=0;
    #pragma omp parallel for reduction(+:corr) schedule(static)
    for(int a=0;a<q;++a) {
        int u=p.start[a],w=p.start[a+1]-u;
        f.weights[a]=w;
        f.begin[a+1]=degree(g,u)-(w-1);
        corr+=choose3(w)+choose2(w)*U64(f.begin[a+1]);
    }
    f.correction=corr;
    std::partial_sum(f.begin.begin(),f.begin.end(),f.begin.begin());
    f.dst.resize(f.begin.back());
    vector<int> deg(q);
    #pragma omp parallel for schedule(dynamic,128)
    for(int a=0;a<q;++a) {
        const int u=p.start[a],finish=g.offset[u+1];
        int wr=f.begin[a];
        for(int k=g.offset[u];k<finish;) {
            int v=g.columns[k], b=p.owner_index[v];
            if constexpr(skip) {
                // The representative is its interval's first ID. Every foreign
                // interval starts at its first ID; the own run omits u itself.
                if(b!=a) f.dst[wr++]=b;
                k+=p.start[b+1]-v;
            } else {
                if(b!=a && v==p.start[b]) f.dst[wr++]=b;
                ++k;
            }
        }
        deg[a]=wr-f.begin[a];
    }
    #pragma omp parallel for schedule(dynamic,128)
    for(int a=0;a<q;++a) {
        int wr=f.begin[a],last=wr+deg[a];
        for(int k=wr;k<last;++k) {
            int b=f.dst[k];
            if(deg[b]>deg[a] || (deg[a]==deg[b] && b>a)) f.dst[wr++]=b;
        }
        f.end[a]=wr;
    }
    return f;
}

// Byte marking on unit graphs and weighted marking for quotient graphs.
template<bool weighted>
U64 count_lists(const vector<int>& columns,const vector<int>& start,const vector<int>& end,
                const vector<int>& weight) {
    const int n=int(end.size()); U64 sum=0;
    using Mark=std::conditional_t<weighted,int,unsigned char>;
    #pragma omp parallel reduction(+:sum)
    {
        vector<Mark> mark(n);
        #pragma omp for schedule(dynamic,32)
        for(int u=0;u<n;++u) {
            const int lo=start[u],hi=end[u];
            if(hi-lo<2) continue;
            for(int i=lo;i<hi;++i) {
                int v=columns[i];mark[v]=weighted ? weight[v] : 1;
            }
            U64 count=0;
            for(int i=lo;i<hi;++i) {
                int v=columns[i];U64 shared=0;
                for(int j=start[v];j<end[v];++j) shared+=mark[columns[j]];
                count+=weighted ? U64(weight[v])*shared : shared;
            }
            sum+=weighted ? U64(weight[u])*count : count;
            for(int i=lo;i<hi;++i)mark[columns[i]]=0;
        }
    }
    return sum;
}

template<bool skip>
U64 interval_count(const Input& g) {
    auto groups=intervals(g);
    auto rows=make_rows<skip>(g,groups);
    return rows.correction+count_lists<true>(rows.dst,rows.begin,rows.end,rows.weights);
}

// A conventional ID-oriented neighbor marker. Existing sorted input supplies
// its forward lists. Mark just the suffix above the first neighbor.
U64 view_count(const Input& g) {
    const int n=int(g.offset.size())-1;
    vector<int> first(n);
    #pragma omp parallel for schedule(static)
    for (int u=0;u<n;++u) first[u]=std::lower_bound(g.columns.begin()+g.offset[u],
                              g.columns.begin()+g.offset[u+1],u)-g.columns.begin();
    U64 total=0;
    #pragma omp parallel reduction(+:total)
    {
        vector<unsigned char> mark(n);
        #pragma omp for schedule(dynamic,32)
        for(int u=0;u<n;++u) {
            const int lo=first[u],hi=g.offset[u+1];
            if(hi-lo<2)continue;
            for(int i=lo+1;i<hi;++i)mark[g.columns[i]]=1;
            for(int i=lo;i<hi-1;++i) {
                int v=g.columns[i],j=first[v],limit=g.offset[v+1];
                const int maxid=g.columns[hi-1];
                if(j<limit && g.columns[j]<=maxid) {
                    if(limit-j>4LL*(hi-i)) {
                        for(int k=i+1;k<hi && j<limit;++k) {
                            int x=g.columns[k];
                            j=std::lower_bound(g.columns.begin()+j,g.columns.begin()+limit,x)-g.columns.begin();
                            if(j<limit && x==g.columns[j]){++j;++total;}
                        }
                    } else {
                        for(;j<limit;++j)total+=mark[g.columns[j]];
                    }
                }
            }
            for(int i=lo+1;i<hi;++i)mark[g.columns[i]]=0;
        }
    }
    return total;
}

U64 full_count(const Input& g) {
    auto c=scan_repair(g);auto q=contract(g,c);auto t=count_classes(q);
    return t[0]+t[1]+t[2];
}
