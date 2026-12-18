// run.sh supplies Input and read_matrix from the shared Matrix Market reader.
#include "matrix-reader.hpp"
#include <parallel/algorithm>
#include <array>
#include <unordered_set>

struct Fingerprint { U64 sum; int id; };
struct Classes { vector<int> representative, sizes, id; };
struct ForwardQuotient { vector<int> off, dst, sizes; };

U64 mix(U64 x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}

int degree(const Input& g,int u) { return g.offset[u+1]-g.offset[u]; }

// Compare N[u] and N[v] by comparing the three contiguous segments around
// their two self entries. self[u] is u's insertion position in the open row.
bool equal_closed(const Input& g,const vector<int>& self,int u,int v) {
    if(u==v) return true;
    if(u>v) std::swap(u,v);
    const int d=degree(g,u), a=self[u], b=self[v];
    if(d!=degree(g,v) || a>=b) return false;
    const int* x=g.columns.data()+g.offset[u];
    const int* y=g.columns.data()+g.offset[v];
    return y[a]==u && x[b-1]==v &&
        std::equal(x,x+a,y) &&
        std::equal(x+a,x+b-1,y+a+1) &&
        std::equal(x+b,x+d,y+b);
}

int closed_at(const Input& g,const vector<int>& self,int u,int i) {
    if(i==self[u]) return u;
    return g.columns[g.offset[u]+i-(i>self[u])];
}

// In the unlikely event of a fingerprint collision between distinct classes,
// use exact lexicographic order so candidate pairs do not degenerate to a
// pairwise scan. Input ID breaks ties, keeping the representative deterministic.
void resolve_collision(const Input& g,const vector<int>& self,vector<Fingerprint>& keys,
                       int lo,int hi,Classes& cls) {
    auto less=[&](const Fingerprint& a,const Fingerprint& b) {
        const int na=degree(g,a.id)+1, nb=degree(g,b.id)+1;
        for(int i=0;i<std::min(na,nb);++i) {
            int x=closed_at(g,self,a.id,i), y=closed_at(g,self,b.id,i);
            if(x!=y) return x<y;
        }
        return na==nb ? a.id<b.id : na<nb;
    };
    std::sort(keys.begin()+lo,keys.begin()+hi,less);
    int rep=keys[lo].id;
    for(int i=lo;i<hi;++i) {
        int u=keys[i].id;
        if(!equal_closed(g,self,u,rep)) rep=u;
        cls.representative[u]=rep;
        ++cls.sizes[rep];
    }
}

Classes find_classes(const Input& g,U64 mask=~U64(0)) {
    int n=g.offset.size()-1;
    Classes cls{vector<int>(n),vector<int>(n),vector<int>(n,-1)};
    vector<Fingerprint> keys(n);
    vector<int> self(n);
    vector<U64> key(n);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) key[u]=mix(u);
    #pragma omp parallel for schedule(dynamic,128)
    for(int u=0;u<n;++u) {
        const int lo=g.offset[u], hi=g.offset[u+1];
        auto first=g.columns.begin()+lo;
        self[u]=std::lower_bound(first,g.columns.begin()+hi,u)-first;
        U64 sum=key[u];
        for(int i=lo;i<hi;++i) sum+=key[g.columns[i]];
        keys[u]={sum & mask,u};
    }
    __gnu_parallel::sort(keys.begin(),keys.end(),[](const Fingerprint& a,const Fingerprint& b) {
        return a.sum==b.sum ? a.id<b.id : a.sum<b.sum;
    });
    vector<int> cuts;
    cuts.reserve(n+1);
    for(int i=0;i<n;++i) if(i==0 || keys[i].sum!=keys[i-1].sum) cuts.push_back(i);
    cuts.push_back(n);
    #pragma omp parallel for schedule(dynamic,128)
    for(int k=0;k<int(cuts.size())-1;++k) {
        const int lo=cuts[k], hi=cuts[k+1], rep=keys[lo].id;
        bool matched=true;
        for(int i=lo+1;i<hi;++i)
            if(!equal_closed(g,self,rep,keys[i].id)) { matched=false; break; }
        if(!matched) { resolve_collision(g,self,keys,lo,hi,cls); continue; }
        cls.sizes[rep]=hi-lo;
        for(int i=lo;i<hi;++i) cls.representative[keys[i].id]=rep;
    }
    return cls;
}

ForwardQuotient contract(const Input& g,Classes& cls) {
    vector<int> reps;
    const int n=g.offset.size()-1;
    for(int u=0;u<n;++u) if(cls.representative[u]==u) {
        cls.id[u]=reps.size();
        reps.push_back(u);
    }
    const int q=reps.size();
    vector<int> qdegree(q);
    ForwardQuotient f{vector<int>(q+1),{},vector<int>(q)};
    // Adjacent classes form a complete bipartite graph. The representative's
    // row therefore contains the representative of each neighboring class.
    #pragma omp parallel for schedule(dynamic,128)
    for(int a=0;a<q;++a) {
        const int u=reps[a];
        f.sizes[a]=cls.sizes[u];
        int d=0;
        for(int i=g.offset[u];i<g.offset[u+1];++i) d+=cls.id[g.columns[i]]>=0;
        qdegree[a]=d;
    }
    auto later=[&](int a,int b) {
        return b>=0 && (qdegree[b]>qdegree[a] || (qdegree[b]==qdegree[a] && b>a));
    };
    #pragma omp parallel for schedule(dynamic,128)
    for(int a=0;a<q;++a) {
        int u=reps[a], d=0;
        for(int i=g.offset[u];i<g.offset[u+1];++i) d+=later(a,cls.id[g.columns[i]]);
        f.off[a+1]=d;
    }
    std::partial_sum(f.off.begin(),f.off.end(),f.off.begin());
    f.dst.resize(f.off.back());
    #pragma omp parallel for schedule(dynamic,128)
    for(int a=0;a<q;++a) {
        int u=reps[a], j=f.off[a];
        for(int i=g.offset[u];i<g.offset[u+1];++i) {
            int b=cls.id[g.columns[i]];
            if(later(a,b)) f.dst[j++]=b;
        }
    }
    return f;
}

U64 choose2(U64 s) {return s*(s-1)/2;}
U64 choose3(U64 s) {return s<3 ? 0 : s*(s-1)*(s-2)/6;}

std::array<U64,3> count_classes(const ForwardQuotient& q) {
    const int n=q.sizes.size();
    U64 inside=0,pair=0,triple=0;
    #pragma omp parallel reduction(+:inside,pair,triple)
    {
        vector<int> mark(n);
        #pragma omp for schedule(dynamic,64)
        for(int a=0;a<n;++a) {
            U64 sa=q.sizes[a], ca=choose2(sa);
            inside+=choose3(sa);
            const int lo=q.off[a], hi=q.off[a+1];
            for(int i=lo;i<hi;++i) {
                int b=q.dst[i]; U64 sb=q.sizes[b];
                mark[b]=q.sizes[b]; pair+=ca*sb+sa*choose2(sb);
            }
            if(hi-lo>=2) {
                for(int i=lo;i<hi;++i) {
                    const int b=q.dst[i];
                    U64 common_mass=0;
                    for(int j=q.off[b];j<q.off[b+1];++j) common_mass+=mark[q.dst[j]];
                    triple+=sa*q.sizes[b]*common_mass;
                }
            }
            for(int i=lo;i<hi;++i) mark[q.dst[i]]=0;
        }
    }
    return {inside,pair,triple};
}

// Direct singleton control. Marking only needs a valid acyclic orientation;
// neighbor lists can stay in the input ID order within each forward row.
Graph direct_forward(const Input& g) {
    const int n=g.offset.size()-1;
    vector<U64> rank(n);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) rank[u]=(U64(degree(g,u))<<32)|unsigned(u);
    Graph f{vector<int>(n+1),{},{}};
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        int d=0;
        for(int i=g.offset[u];i<g.offset[u+1];++i) d+=rank[g.columns[i]]>rank[u];
        f.off[u+1]=d;
    }
    std::partial_sum(f.off.begin(),f.off.end(),f.off.begin());
    f.dst.resize(f.off.back());
    #pragma omp parallel for schedule(dynamic,128)
    for(int u=0;u<n;++u) {
        int j=f.off[u];
        for(int i=g.offset[u];i<g.offset[u+1];++i) {
            int v=g.columns[i];
            if(rank[v]>rank[u]) f.dst[j++]=v;
        }
    }
    return f;
}

template<bool cyclic>
U64 direct_count(const Graph& f) {
    U64 total=0;
    #pragma omp parallel reduction(+:total)
    {
        vector<unsigned char> mark(f.n());
        auto count_row=[&](int u) {
            U64 result=0;
            int lo=f.off[u], hi=f.off[u+1];
            if(hi-lo<2) return result;
            for(int i=lo;i<hi;++i) mark[f.dst[i]]=1;
            for(int i=lo;i<hi;++i) {
                int v=f.dst[i];
                for(int j=f.off[v];j<f.off[v+1];++j) result+=mark[f.dst[j]];
            }
            for(int i=lo;i<hi;++i) mark[f.dst[i]]=0;
            return result;
        };
        if constexpr(cyclic) {
            #pragma omp for schedule(static,1)
            for(int u=0;u<f.n();++u) total+=count_row(u);
        } else {
            #pragma omp for schedule(dynamic,64)
            for(int u=0;u<f.n();++u) total+=count_row(u);
        }
    }
    return total;
}

void bench_direct(const Input& g,const char* name,int workers,int reps,U64 expected) {
    std::mt19937 rng(869);
    vector<int> modes={0,1};
    for(int rep=-1;rep<reps;++rep) {
        std::shuffle(modes.begin(),modes.end(),rng);
        for(int mode:modes) {
            auto t0=Clock::now(); auto f=direct_forward(g); auto t1=Clock::now();
            U64 total=mode ? direct_count<true>(f) : direct_count<false>(f);
            auto t2=Clock::now();
            if(total!=expected) throw std::runtime_error("singleton baseline mismatch");
            if(rep>=0) std::cout<<name<<','<<workers<<','<<rep<<','<<(mode?"cyclic":"dynamic64")
                <<','<<total<<','<<ms(t0,t1)<<','<<ms(t1,t2)<<','<<ms(t0,t2)<<std::endl;
        }
    }
}

void test_small() {
    for(int n=0;n<=6;++n) {
        const int bits=n*(n-1)/2;
        for(unsigned mask=0;mask<(1u<<bits);++mask) {
            bool a[6][6]{};
            unsigned x=mask;
            for(int u=0;u<n;++u) for(int v=0;v<u;++v) {
                a[u][v]=a[v][u]=(x&1); x>>=1;
            }
            Input g{{0},{}};
            U64 expected=0;
            for(int u=0;u<n;++u) {
                for(int v=0;v<n;++v) if(a[u][v]) g.columns.push_back(v);
                g.offset.push_back(g.columns.size());
                for(int v=0;v<u;++v) for(int w=0;w<v;++w) expected+=a[u][v]&&a[v][w]&&a[w][u];
            }
            for(U64 hash_mask:{~U64(0),U64(0)}) {
                auto cls=find_classes(g,hash_mask);
                auto as=count_classes(contract(g,cls));
                if(as[0]+as[1]+as[2]!=expected) throw std::runtime_error("cubic oracle mismatch");
            }
        }
    }
    std::cout<<"33,868 labelled graphs, two fingerprint modes including forced collisions, all passed\n";
}

int main(int argc,char**argv) {
    if(argc==2 && std::string(argv[1])=="check") {
        omp_set_dynamic(0);omp_set_num_threads(1);test_small();return 0;
    }
    if(argc!=6 && argc!=7) throw std::runtime_error("quotient file.mtx label gold workers repetitions [direct]");
    const U64 expected=std::stoull(argv[3]);
    omp_set_dynamic(0);omp_set_num_threads(std::stoi(argv[4]));
    auto g=read_matrix(argv[1]);
    std::cout<<std::fixed<<std::setprecision(5);
    if(argc==7) {
        if(std::string(argv[6])!="direct") throw std::runtime_error("unknown mode");
        bench_direct(g,argv[2],std::stoi(argv[4]),std::stoi(argv[5]),expected);
        return 0;
    }
    for(int rep=-1;rep<std::stoi(argv[5]);++rep) {
        auto t0=Clock::now();
        auto cls=find_classes(g);
        auto t1=Clock::now();
        auto q=contract(g,cls);
        auto t2=Clock::now();
        auto counts=count_classes(q);
        auto t3=Clock::now();
        U64 total=std::accumulate(counts.begin(),counts.end(),U64(0));
        if(total!=expected) throw std::runtime_error("independent count mismatch");
        if(rep>=0) std::cout<<argv[2]<<','<<argv[4]<<','<<rep<<','<<g.offset.size()-1<<','<<g.columns.size()/2
            <<','<<q.sizes.size()<<','<<q.dst.size()<<','<<counts[0]<<','<<counts[1]<<','<<counts[2]<<','<<total
            <<','<<ms(t0,t1)<<','<<ms(t1,t2)<<','<<ms(t2,t3)<<','<<ms(t0,t3)<<std::endl;
    }
}
