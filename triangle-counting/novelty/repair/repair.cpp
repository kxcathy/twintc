// Exact locality-first discovery of critical cliques; see README.md.
#include "local-helpers.hpp"
#define TC_HAS_QUOTIENT
#define TC_TABLE_NO_MAIN
#include "../hash/hash.cpp"

struct FlagStats { size_t vertices=0, arcs=0; };

// Table slots and signatures use compact indices, so memory for repair is O(f)
// when f of the n input vertices are ambiguous. All row metadata is immutable.
void repair_flags(const Input& g,const vector<int>& self,const vector<Bounds>& bounds,
                  const vector<int>& flagged,Classes& cls,bool force) {
    const size_t f=flagged.size();
    if(f==0) return;
    size_t cap=1;
    while(cap/2<f) cap*=2;
    auto table=std::make_unique<std::atomic<int>[]>(cap);
    vector<RowKey> keys(f);
    #pragma omp parallel for schedule(static)
    for(size_t j=0;j<cap;++j) table[j].store(-1,std::memory_order_relaxed);
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<f;++i) {
        const int u=flagged[i], d=degree(g,u);
        keys[i]=force ? RowKey{0,0,0,0} :
            RowKey{d,bounds[u].minimum,closed_at(g,self,u,d/2),bounds[u].maximum};
    }
    #pragma omp parallel for schedule(dynamic,128)
    for(size_t i=0;i<f;++i) {
        const auto k=keys[i];
        const int u=flagged[i];
        U64 h=mix((U64(k.d)<<32)|unsigned(k.lo))^mix((U64(k.mid)<<32)|unsigned(k.hi));
        for(size_t j=h&(cap-1);;j=(j+1)&(cap-1)) {
            int v=table[j].load(std::memory_order_relaxed);
            if(v<0 && table[j].compare_exchange_strong(v,i,std::memory_order_relaxed)) {
                cls.representative[u]=u; break;
            }
            if(same_key(k,keys[v]) && equal_closed(g,self,u,flagged[v])) {
                cls.representative[u]=flagged[v]; break;
            }
        }
    }
}

Classes scan_repair(const Input& g,FlagStats* stats=nullptr,bool force=false,
                    vector<int>* flag_ids=nullptr) {
    const int n=g.offset.size()-1;
    Classes cls{vector<int>(n),vector<int>(n),vector<int>(n,-1)};
    vector<int> self(n);
    vector<Bounds> bounds(n);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        const auto b=g.columns.begin()+g.offset[u], e=g.columns.begin()+g.offset[u+1];
        self[u]=std::lower_bound(b,e,u)-b;
        bounds[u]=b==e ? Bounds{u,u} : Bounds{std::min(u,*b),std::max(u,*(e-1))};
    }
    vector<vector<int>> pieces(omp_get_max_threads());
    #pragma omp parallel
    {
        vector<int> flagged;
        #pragma omp for schedule(dynamic,128)
        for(int u=0;u<n;++u) {
            const int d=degree(g,u), b=g.offset[u], e=b+self[u];
            const auto f=bounds[u];
            int owner=u, failures=0;
            for(int j=b;j<e;++j) {
                const int v=g.columns[j];
                if(degree(g,v)!=d || f.minimum!=bounds[v].minimum || f.maximum!=bounds[v].maximum)
                    continue;
                if(equal_closed(g,self,u,v)) { owner=v; break; }
                if(++failures==2) { flagged.push_back(u); break; }
            }
            cls.representative[u]=owner;
        }
        pieces[omp_get_thread_num()]=std::move(flagged);
    }
    size_t nf=0;
    for(const auto& piece:pieces) nf+=piece.size();
    vector<int> flags;
    flags.reserve(nf);
    for(const auto& piece:pieces) flags.insert(flags.end(),piece.begin(),piece.end());
    repair_flags(g,self,bounds,flags,cls,force);
    // Roots are known only after resolving the ambiguous classes.
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) cls.sizes[u]=cls.representative[u]==u;
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        int r=cls.representative[u];
        if(u!=r) {
            #pragma omp atomic update
            ++cls.sizes[r];
        }
    }
    if(stats) {
        stats->vertices=nf;
        stats->arcs=0;
        for(int u:flags) stats->arcs+=degree(g,u);
    }
    if(flag_ids) *flag_ids=std::move(flags);
    return cls;
}

void check_membership(const Classes& c,const Classes& exact,bool complete) {
    size_t n=c.id.size();
    vector<int> size(n);
    for(size_t u=0;u<n;++u) {
        int v=c.representative[u], ref=exact.representative[u];
        if(v<0 || v>=int(n) || c.representative[v]!=v || exact.representative[v]!=ref)
            throw std::runtime_error("invalid equivalence relation");
        if(complete && c.sizes[v]!=exact.sizes[ref]) throw std::runtime_error("split exact class");
        ++size[v];
    }
    if(c.sizes!=size) throw std::runtime_error("multiplicity mismatch");
}
Input to_csr(vector<vector<int>> rows) {
    Input g{{0},{}};
    for(auto& row:rows) {
        std::sort(row.begin(),row.end());
        g.columns.insert(g.columns.end(),row.begin(),row.end());g.offset.push_back(g.columns.size());
    }
    return g;
}
void oracle(const Input& g,bool force, bool fixture=false) {
    const int n=g.offset.size()-1;
    vector<vector<int>> closed(n);
    Classes ref{vector<int>(n),vector<int>(n),vector<int>(n,-1)};
    U64 gold=0;
    for(int u=0;u<n;++u) {
        auto b=g.columns.begin()+g.offset[u],e=g.columns.begin()+g.offset[u+1];
        closed[u]=vector<int>(b,e); closed[u].insert(std::lower_bound(closed[u].begin(),closed[u].end(),u),u);
        int v=0;while(closed[v]!=closed[u]) ++v;
        ref.representative[u]=v; ++ref.sizes[v];
        for(auto j=b;j!=e && *j<u;++j)for(auto k=b;k!=j;++k)
            gold+=std::binary_search(g.columns.begin()+g.offset[*j],g.columns.begin()+g.offset[*j+1],*k);
    }
    vector<int> flags;
    auto c=scan_repair(g,nullptr,force,&flags);
    check_membership(c,ref,true);
    vector<int> flagged(n);
    for(int u:flags)++flagged[ref.representative[u]];
    for(int u=0;u<n;++u)if(flagged[u]!=0 && flagged[u]!=ref.sizes[u])throw std::runtime_error("partial flag");
    if(fixture && (flagged[3]!=2 || local_classes(g,n,2).representative[4]!=4))throw std::runtime_error("last-candidate repair");
    auto terms=count_classes(contract(g,c));
    if(std::accumulate(terms.begin(),terms.end(),U64(0))!=gold)throw std::runtime_error("cubic oracle");
}
void checks() {
    omp_set_dynamic(0);omp_set_num_threads(1);
    size_t graphs=0;
    for(int n=0;n<=6;++n)for(int mask=0;mask<(1<<(n*(n-1)/2));++mask) {
        vector<vector<int>> rows(n);int bit=0;
        for(int u=0;u<n;++u)for(int v=0;v<u;++v,++bit)if(mask&(1<<bit)) {rows[u].push_back(v);rows[v].push_back(u);}
        auto g=to_csr(rows);
        oracle(g,false);oracle(g,true);++graphs;
    }
    // For the lower-ID twin 3, the second failed comparison is the last
    // lower-ID eligible candidate. Both 3 and 4 must be handed to the table.
    vector<vector<int>> rows(10);
    auto edge=[&](int u,int v){rows[u].push_back(v);rows[v].push_back(u);};
    for(int u:{1,2,3,4}){edge(0,u);edge(u,9);}
    for(int u:{1,2}){edge(u,3);edge(u,4);}
    edge(1,5);edge(2,6);edge(3,4);
    const auto fixture=to_csr(rows);
    for(int p:{1,4}) {
        omp_set_num_threads(p);oracle(fixture,false,true);oracle(fixture,true,true);
    }
    // Hundreds of ambiguous classes force separate slots under one hash and
    // allow several OpenMP dynamic chunks to race for those slots.
    vector<vector<int>> replicated(10*300);
    for(int i=0;i<300;++i)for(int u=0;u<10;++u)for(int v:rows[u])
        replicated[10*i+u].push_back(10*i+v);
    const auto many=to_csr(replicated);
    for(int rep=0;rep<4;++rep) oracle(many,true);
    std::cout<<graphs<<" labelled graphs through 6 vertices; complete partition, all-or-none flags and cubic count; forced table collisions; boundary fixture at 1/4 workers and 300 forced-collision classes at 4 workers passed.\n";
}
int main(int argc,char**argv) {
    if(argc==2 && std::string(argv[1])=="check") {checks();return 0;}
    if(argc!=8)throw std::runtime_error("repair graph.mtx name expected threads seed reps perm");
    int p=std::stoi(argv[4]), seed=std::stoi(argv[5]), perm=std::stoi(argv[7]);
    omp_set_dynamic(0);omp_set_num_threads(p);
    auto g=read_matrix(argv[1]);if(perm)g=relabel(g,perm);
    const U64 target=std::stoull(argv[3]);
    int n=g.offset.size()-1;
    auto ref=find_classes(g);
    const int classes=count_roots(ref), edges=contract(g,ref).dst.size();
    FlagStats stats;
    auto validated=scan_repair(g,&stats);
    check_membership(validated,ref,true);
    auto partial=local_classes(g,n,2);
    int recovered=0;
    for(int u=0;u<n;++u)if(ref.representative[u]==u && ref.sizes[u]>1 && partial.sizes[u]!=ref.sizes[u]) ++recovered;
    vector<int> modes={0,1,2}; const char* names[]={"scan2","table","repair"};
    std::mt19937 rng(seed);
    for(int r=-1;r<std::stoi(argv[6]);++r) {
        std::shuffle(modes.begin(),modes.end(),rng);
        for(int mode:modes) {
            auto t=Clock::now();
            auto c=mode==0?local_classes(g,n,2):(mode==1?table_classes(g):scan_repair(g));
            int roots=count_roots(c); auto a=Clock::now();
            auto q=contract(g,c);auto b=Clock::now();
            auto terms=count_classes(q);auto e=Clock::now();
            U64 total=std::accumulate(terms.begin(),terms.end(),U64(0));
            if(total!=target || (mode && (roots!=classes || int(q.dst.size())!=edges)))throw std::runtime_error("count/quotient mismatch");
            check_membership(c,ref,mode!=0);
            if(r>=0)std::cout<<argv[2]<<','<<perm<<','<<p<<','<<seed<<','<<r<<','<<names[mode]<<','<<n<<','<<g.columns.size()<<','<<stats.vertices<<','<<stats.arcs<<','<<recovered<<','<<roots<<','<<q.dst.size()<<','<<total<<','<<ms(t,a)<<','<<ms(a,b)<<','<<ms(b,e)<<','<<ms(t,e)<<std::endl;
        }
    }
}
