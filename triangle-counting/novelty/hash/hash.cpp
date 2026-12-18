// Parallel exact hash table comparator for identifying identical closed rows.
#ifndef TC_HAS_QUOTIENT
#define main stock_quotient_main
#include "../quotient/quotient.cpp"
#undef main
#endif
#include <atomic>
#include <memory>

struct RowKey { int d, lo, mid, hi; };
bool same_key(const RowKey& x,const RowKey& y) {
    return x.d==y.d && x.lo==y.lo && x.mid==y.mid && x.hi==y.hi;
}

Classes table_classes(const Input& g, bool force_collisions=false) {
    int n=g.offset.size()-1, capacity=1;
    while(capacity/2<n) capacity*=2;
    Classes cls{vector<int>(n),vector<int>(n),vector<int>(n,-1)};
    vector<RowKey> keys(n);
    vector<int> self(n);
    auto table=std::make_unique<std::atomic<int>[]>(capacity);
    #pragma omp parallel for schedule(static)
    for(int j=0;j<capacity;++j) table[j].store(-1,std::memory_order_relaxed);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        int lo=g.offset[u],hi=g.offset[u+1],d=hi-lo;
        self[u]=std::lower_bound(g.columns.begin()+lo,g.columns.begin()+hi,u)-(g.columns.begin()+lo);
        if(force_collisions) {keys[u]={0,0,0,0};continue;}
        keys[u]={d,closed_at(g,self,u,0),closed_at(g,self,u,d/2),closed_at(g,self,u,d)};
    }
    #pragma omp parallel for schedule(dynamic,128)
    for(int u=0;u<n;++u) {
        const auto& k=keys[u];
        U64 sig=mix((U64(k.d)<<32)|unsigned(k.lo))^mix((U64(k.mid)<<32)|unsigned(k.hi));
        int j=int(sig&(capacity-1));
        while(true) {
            int v=table[j].load(std::memory_order_relaxed);
            if(v<0 && table[j].compare_exchange_strong(v,u,std::memory_order_relaxed)) {
                v=u;
            }
            if(same_key(k,keys[v]) && equal_closed(g,self,u,v)) {
                cls.representative[u]=v;
                break;
            }
            j=(j+1)&(capacity-1);
        }
    }
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        int rep=cls.representative[u];
        #pragma omp atomic update
        ++cls.sizes[rep];
    }
    return cls;
}

#ifndef TC_TABLE_NO_MAIN
int main(int argc,char**argv) {
    if(argc==2 && std::string(argv[1])=="check") {
        omp_set_dynamic(0);omp_set_num_threads(1);
        unsigned graphs=0;
        for(int n=0;n<=6;++n) for(unsigned mask=0;mask<(1u<<(n*(n-1)/2));++mask) {
            Input g{{0},{}}; bool a[6][6]{}; U64 expected=0;
            int bit=0;
            for(int u=0;u<n;++u)for(int v=0;v<u;++v,++bit)a[u][v]=a[v][u]=(mask>>bit)&1u;
            for(int u=0;u<n;++u) {
                for(int v=0;v<n;++v)if(a[u][v])g.columns.push_back(v);
                g.offset.push_back(g.columns.size());
                for(int v=0;v<u;++v)for(int w=0;w<v;++w)expected+=a[u][v]&&a[v][w]&&a[w][u];
            }
            for(bool force:{false,true}) {
                auto cls=table_classes(g,force);
                auto result=count_classes(contract(g,cls));
                if(std::accumulate(result.begin(),result.end(),U64(0))!=expected)
                    throw std::runtime_error("failed cubic oracle");
            }
            ++graphs;
        }
        std::cout<<graphs<<" graphs, default and all-equal signatures passed\n";return 0;
    }
    if(argc!=6) throw std::runtime_error("table graph.mtx label gold workers reps");
    int p=std::stoi(argv[4]);omp_set_dynamic(0);omp_set_num_threads(p);
    auto g=read_matrix(argv[1]);auto gold=std::stoull(argv[3]);
    vector<int> modes={0,1};std::mt19937 gen(9981);
    for(int r=-1;r<std::stoi(argv[5]);++r){
        std::shuffle(modes.begin(),modes.end(),gen);
        for(int mode:modes) {
            auto t=Clock::now();auto c=mode?table_classes(g):find_classes(g);auto a=Clock::now();
            auto q=contract(g,c);auto b=Clock::now(); auto counts=count_classes(q);auto e=Clock::now();
            auto total=std::accumulate(counts.begin(),counts.end(),U64(0));
            if(total!=gold) throw std::runtime_error("wrong count");
            if(r>=0) std::cout<<argv[2]<<','<<p<<','<<r<<','<<(mode?"table":"sorted-hash")<<','<<q.sizes.size()<<','<<q.dst.size()<<','<<total<<','<<ms(t,a)<<','<<ms(a,b)<<','<<ms(b,e)<<','<<ms(t,e)<<std::endl;
        }
    }
}
#endif
