#include "quotient-helpers.hpp"
#include "relabel.hpp"

struct Bounds { int minimum, maximum; };
Classes local_classes(const Input& g,int cap=32,int budget=2,bool signatures=true) {
    const int n=int(g.offset.size())-1;
    Classes cls{vector<int>(n),vector<int>(n),vector<int>(n,-1)};
    vector<int> self(n);
    vector<Bounds> filters(n);
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        int begin=g.offset[u],end=g.offset[u+1];
        auto lo=g.columns.begin()+begin;
        self[u]=std::lower_bound(lo,g.columns.begin()+end,u)-lo;
        filters[u]=begin==end ? Bounds{u,u} :
            Bounds{std::min(u,g.columns[begin]),std::max(u,g.columns[end-1])};
    }
    #pragma omp parallel for schedule(dynamic,128)
    for(int u=0;u<n;++u) {
        const int d=degree(g,u),begin=g.offset[u];
        const int limit=std::min(self[u],cap);
        int owner=u,used=0;
        const auto f=filters[u];
        for(int k=0;k<limit && used<budget;++k) {
            int v=g.columns[begin+k];
            if(degree(g,v)!=d) continue;
            if(signatures && (f.minimum!=filters[v].minimum || f.maximum!=filters[v].maximum)) continue;
            ++used;
            if(equal_closed(g,self,u,v)) {owner=v;break;}
        }
        cls.representative[u]=owner;
        cls.sizes[u]=owner==u;
    }
    #pragma omp parallel for schedule(static)
    for(int u=0;u<n;++u) {
        const int root=cls.representative[u];
        if(root!=u) {
            #pragma omp atomic update
            ++cls.sizes[root];
        }
    }
    return cls;
}

void verify_partition(const Input& g, const Classes& c) {
    const int n=c.id.size();
    vector<int> sizes(n);
    for(int u=0;u<n;++u) {
        int r=c.representative[u];
        if(r>u || c.representative[r]!=r)throw std::logic_error("representative is not a root");
        ++sizes[r];
        if(r==u)continue;
        vector<int> a(g.columns.begin()+g.offset[u],g.columns.begin()+g.offset[u+1]);
        vector<int> b(g.columns.begin()+g.offset[r],g.columns.begin()+g.offset[r+1]);
        a.insert(std::lower_bound(a.begin(),a.end(),u),u);
        b.insert(std::lower_bound(b.begin(),b.end(),r),r);
        if(a!=b) throw std::logic_error("unsound local class");
    }
    if(sizes!=c.sizes)throw std::logic_error("class multiplicity");
}

void check() {
    omp_set_dynamic(0);omp_set_num_threads(1);
    size_t checked=0;
    for(int n=0;n<=6;++n) {
        for(unsigned mask=0;mask<(1u<<(n*(n-1)/2));++mask) {
            Input g{{0},{}};
            bool a[6][6]{};
            unsigned b=mask;
            for(int u=0;u<n;++u)for(int v=0;v<u;++v) {a[u][v]=a[v][u]=b&1;b>>=1;}
            U64 gold=0;
            for(int u=0;u<n;++u) {
                for(int v=0;v<n;++v)if(a[u][v])g.columns.push_back(v);
                g.offset.push_back(g.columns.size());
                for(int v=0;v<u;++v)for(int w=0;w<v;++w)gold+=a[u][v]&&a[u][w]&&a[v][w];
            }
            const auto full=find_classes(g);
            for(bool signature:{true,false})for(int cap:{1,32}) {
                auto c=local_classes(g,cap,2,signature);
                verify_partition(g,c);
                // In each complete true-twin class either every member found
                // its minimum or every member stayed singleton.
                vector<int> counts(n);
                for(int u=0;u<n;++u)counts[full.representative[u]]+=c.representative[u]!=u;
                for(int u=0;u<n;++u) if(counts[u]!=0 && counts[u]!=full.sizes[u]-1)
                    throw std::logic_error("partially captured class");
                auto terms=count_classes(contract(g,c));
                if(std::accumulate(terms.begin(),terms.end(),U64(0))!=gold)
                    throw std::logic_error("cubic oracle");
            }
            ++checked;
        }
    }
    // 40 lower-ID unrelated vertices have the same degree as 40 and 41,
    // the sole true-twin pair. Their private leaves make them distinguishable.
    const int r=40,t=41,n=42+40*39;
    vector<vector<int>> lists(n);
    auto edge=[&](int u,int v){lists[u].push_back(v);lists[v].push_back(u);};
    edge(r,t);
    for(int u=0;u<40;++u){edge(u,r);edge(u,t);for(int k=0;k<39;++k)edge(u,42+39*u+k);}
    Input g{{0},{}};
    for(auto& l:lists){std::sort(l.begin(),l.end());g.columns.insert(g.columns.end(),l.begin(),l.end());g.offset.push_back(g.columns.size());}
    if(local_classes(g,32,2,true).representative[t]!=t ||
       local_classes(g,n,2,false).representative[t]!=t ||
       local_classes(g,n,n,false).representative[t]!=r)
        throw std::logic_error("cap and exhausted verification-budget fixtures");
    // Vertices 1,2,3,4 all have degree five and closed extrema 0,9.
    // Distinct private neighbors of 1 and 2 exhaust both verifications
    // before vertex 4 reaches its genuine twin 3.
    vector<vector<int>> rows(10);
    auto add=[&](int u,int v){rows[u].push_back(v);rows[v].push_back(u);};
    for(int u:{1,2,3,4}) {add(0,u);add(u,9);}
    for(int u:{1,2}) {add(u,3);add(u,4);}
    add(1,5);add(2,6);add(3,4);
    Input collision{{0},{}};
    for(auto& row:rows){
        std::sort(row.begin(),row.end());
        collision.columns.insert(collision.columns.end(),row.begin(),row.end());
        collision.offset.push_back(collision.columns.size());
    }
    if(local_classes(collision,10,2).representative[4]!=4 ||
       local_classes(collision,10,3).representative[4]!=3)
        throw std::logic_error("natural degree/min/max collision");
    std::cout<<checked<<" labelled graphs; 4 capped/filter settings; cubic counts, root IDs and class multiplicities checked. Cap-only, forced-collision and genuine degree/min/max collision fixtures passed.\n";
}

enum class Variant { Fingerprint, Local, Unlimited, Direct, Cyclic };
const char* label(Variant v) {
    switch(v) {
        case Variant::Fingerprint:return "fingerprint";
        case Variant::Local:return "local32x2";
        case Variant::Unlimited:return "local_unlimited";
        case Variant::Direct:return "direct64";
        case Variant::Cyclic:return "cyclic";
    }
    throw std::runtime_error("bad variant");
}

// Count roots during class discovery accounting and enable the same singleton
// fast path for both complete and partial detectors.
int count_roots(const Classes& cls) {
    int roots=0;
    #pragma omp parallel for reduction(+:roots) schedule(static)
    for(int u=0;u<int(cls.sizes.size());++u)roots+=cls.representative[u]==u;
    return roots;
}
int main(int argc,char**argv) {
    if(argc==2 && std::string(argv[1])=="check") {check();return 0;}
    if(argc!=7 && argc!=8)throw std::runtime_error("local graph.mtx name gold threads process-seed reps [permutation]");
    omp_set_dynamic(0);omp_set_num_threads(std::stoi(argv[4]));
    auto g=read_matrix(argv[1]);
    if(argc==8 && std::stoi(argv[7])!=0)g=relabel(g,std::stoi(argv[7]));
    const int n=int(g.offset.size())-1,seed=std::stoi(argv[5]);
    const U64 gold=std::stoull(argv[3]);
    vector<Variant> policies={Variant::Fingerprint,Variant::Local,Variant::Unlimited,Variant::Direct,Variant::Cyclic};
    std::mt19937 rng(seed);
    std::cout<<std::fixed<<std::setprecision(6);
    for(int rep=-1;rep<std::stoi(argv[6]);++rep) {
        std::shuffle(policies.begin(),policies.end(),rng);
        for(auto v:policies) {
            const auto start=Clock::now();auto discover=start;
            U64 answer=0;int roots=n,qe=g.columns.size()/2;
            if(v==Variant::Direct || v==Variant::Cyclic) {
                auto forward=direct_forward(g);
                answer=v==Variant::Direct?direct_count<false>(forward):direct_count<true>(forward);
            } else {
                auto c=v==Variant::Fingerprint ? find_classes(g) :
                    (v==Variant::Local ? local_classes(g) : local_classes(g,n,n));
                roots=count_roots(c); discover=Clock::now();
                if(roots==n) answer=direct_count<false>(direct_forward(g));
                else {
                    auto q=contract(g,c); qe=q.dst.size();auto counts=count_classes(q);
                    answer=std::accumulate(counts.begin(),counts.end(),U64(0));
                }
            }
            const auto end=Clock::now();
            if(answer!=gold)throw std::runtime_error("count mismatch");
            if(rep>=0)std::cout<<argv[2]<<','<<argv[4]<<','<<seed<<','<<rep<<','<<label(v)<<','
                <<n<<','<<roots<<','<<qe<<','<<answer<<','<<ms(start,discover)<<','<<ms(start,end)<<'\n';
        }
    }
}
