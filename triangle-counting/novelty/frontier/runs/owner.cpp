#pragma once
#include "run.cpp"

// In an immutable symmetric CSR, the input row length is an upper bound on the
// number of oriented edges that can survive in that row. Give each row its own
// slice and record the actual end, retaining the original ID address space.
template<bool compress, bool quotient_degree>
U64 owner_count(const Input& g,const Classes* cls) {
    const int n=int(g.offset.size())-1;
    vector<U64> rank(n);
    vector<int> end(n);
    std::unique_ptr<int[]> dst(new int[g.columns.size()]);
    U64 constant=0;
    #pragma omp parallel for reduction(+:constant) schedule(static)
    for(int u=0;u<n;++u) {
        if constexpr(compress) {
            if(cls->representative[u]!=u) continue;
            const U64 weight=cls->sizes[u];
            constant+=choose3(weight)+choose2(weight)*(U64(degree(g,u))+1-weight);
        }
        int d=degree(g,u);
        if constexpr(quotient_degree) {
            d=0;
            for(int j=g.offset[u];j<g.offset[u+1];++j){
                int v=g.columns[j]; d+=cls->representative[v]==v;
            }
        }
        // Nonowners have rank zero, which can never be later than an owner.
        rank[u]=1+(U64(d)<<32)+unsigned(u);
    }
    #pragma omp parallel for schedule(dynamic,128)
    for(int u=0;u<n;++u) {
        int wr=g.offset[u];
        if(rank[u]) {
            for(int j=wr;j<g.offset[u+1];++j) {
                const int v=g.columns[j];
                dst[wr]=v;
                wr+=rank[v]>rank[u];
            }
        }
        end[u]=wr;
    }
    U64 triangles=0;
    using Mark=std::conditional_t<compress,int,unsigned char>;
    #pragma omp parallel reduction(+:triangles)
    {
        vector<Mark> mark(n);
        #pragma omp for schedule(dynamic,64)
        for(int u=0;u<n;++u) {
            int lo=g.offset[u],hi=end[u];
            if(hi-lo<2)continue;
            for(int i=lo;i<hi;++i) {
                const int v=dst[i];
                if constexpr(compress)mark[v]=cls->sizes[v];else mark[v]=1;
            }
            U64 count=0;
            for(int i=lo;i<hi;++i) {
                const int v=dst[i];U64 shared=0;
                for(int j=g.offset[v];j<end[v];++j)shared+=mark[dst[j]];
                if constexpr(compress)count+=U64(cls->sizes[v])*shared;else count+=shared;
            }
            if constexpr(compress)triangles+=U64(cls->sizes[u])*count;else triangles+=count;
            for(int i=lo;i<hi;++i)mark[dst[i]]=0;
        }
    }
    return triangles+constant;
}

// On large sparse inputs, observe representative redundancy where the time
// would be spent: degree-weighted sampling with a second degree factor.
// Cap the number of costly tests per sampled source before exact confirmation.
bool redundant(const Input& g,int u) {
    int d=degree(g,u);if(d<2)return false;
    int begin=g.offset[u],end=g.offset[u+1];
    const int low=std::min(u,g.columns[begin]),high=std::max(u,g.columns[end-1]);
    auto it=g.columns.begin();
    int pos=std::lower_bound(it+begin,it+end,u)-(it+begin);
    int failures=0;
    for(int i=begin;i<begin+pos;++i) {
        int v=g.columns[i],vb=g.offset[v],ve=g.offset[v+1];
        if(ve-vb!=d || std::min(v,g.columns[vb])!=low || std::max(v,g.columns[ve-1])!=high)continue;
        int other=std::lower_bound(it+vb,it+ve,v)-(it+vb);
        if(other<pos && g.columns[begin+other]==v && g.columns[vb+pos-1]==u &&
           std::equal(it+vb,it+vb+other,it+begin) &&
           std::equal(it+vb+other,it+vb+pos-1,it+begin+other+1) &&
           std::equal(it+vb+pos,it+ve,it+begin+pos))return true;
        if(++failures==2)break;
    }
    return false;
}

struct Estimate { double duplicate, lift, id_work, deg_work; };

// Systematic arc sample with a fixed random point in each stratum. The
// destination and an independent neighbor of the source estimate two-hop work.
Estimate estimate(const Input& g) {
    const size_t m=g.columns.size(),samples=std::min<size_t>(512,m);
    if(!samples)return {};
    double hits=0,lift=0,idwork=0,degwork=0;
    std::mt19937 gen(7919);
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

U64 mapped(const Input& g,bool precise=false) {
    auto c=scan_repair(g);
    if(precise) return owner_count<true,true>(g,&c);
    return owner_count<true,false>(g,&c);
}

// Degree of each quotient row also bounds its forward size. Reserve that much
// once, emit each oriented row once, and keep the used end separately.
template<bool original_degree>
U64 compact_owner(const Input& g,Classes& c) {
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
        constant+=choose3(w)+choose2(w)*U64(external);
        int slots=external;
        if constexpr(!original_degree) {
            slots=0;
            for(int j=g.offset[u];j<g.offset[u+1];++j) slots+=c.id[g.columns[j]]>=0;
        }
        offset[a+1]=slots;
        rank[u]=(U64(original_degree?d:slots)<<32)+unsigned(a)+1;
    }
    std::partial_sum(offset.begin(),offset.end(),offset.begin());
    std::unique_ptr<int[]> dst(new int[offset.back()]);
    #pragma omp parallel for schedule(dynamic,128)
    for(int a=0;a<q;++a) {
        int u=reps[a],w=offset[a];
        for(int j=g.offset[u];j<g.offset[u+1];++j) {
            int v=g.columns[j];
            if(rank[v]>rank[u]) dst[w++]=c.id[v];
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
