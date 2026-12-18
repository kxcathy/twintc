// Build with g++ -O3 -march=native -fopenmp -std=c++17.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <omp.h>
#include <sched.h>
using U64 = std::uint64_t;
using Edge = std::pair<int,int>;
using Clock = std::chrono::steady_clock;
using std::vector;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
struct Graph {
    vector<int> off, dst, by_id;
    int n() const { return int(off.size())-1; }
    int degree(int u) const { return off[u+1]-off[u]; }
};
// Preserve every mentioned vertex, including a vertex occurring only in a loop.
Graph orient(vector<Edge> edges) {
    vector<int> ids;
    for (auto [u,v] : edges) { ids.push_back(u); ids.push_back(v); }
    std::sort(ids.begin(),ids.end());
    ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
    const int n=ids.size();
    for (auto &[u,v] : edges) {
        u=std::lower_bound(ids.begin(),ids.end(),u)-ids.begin();
        v=std::lower_bound(ids.begin(),ids.end(),v)-ids.begin();
        if (u>v) std::swap(u,v);
    }
    std::sort(edges.begin(),edges.end());
    edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
    edges.erase(std::remove_if(edges.begin(),edges.end(),[](Edge e){return e.first==e.second;}),edges.end());
    vector<int> degree(n),rank(n),order(n);
    for (auto [u,v] : edges) { ++degree[u]; ++degree[v]; }
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int a,int b){
        return std::tie(degree[a],a)<std::tie(degree[b],b);
    });
    for (int i=0;i<n;++i) rank[order[i]]=i;
    Graph g{vector<int>(n+1),vector<int>(edges.size()),rank};
    for (auto &[u,v] : edges) {
        u=rank[u]; v=rank[v];
        if (u>v) std::swap(u,v);
        ++g.off[u+1];
    }
    std::partial_sum(g.off.begin(),g.off.end(),g.off.begin());
    auto cursor=g.off;
    for (auto [u,v] : edges) g.dst[cursor[u]++]=v;
    for (int u=0;u<n;++u) std::sort(g.dst.begin()+g.off[u],g.dst.begin()+g.off[u+1]);
    return g;
}
Graph replicate(const Graph& g,int copies) {
    Graph out;
    for (int c=0;c<copies;++c) {
        for (int u=0;u<g.n();++u) {
            out.by_id.push_back(g.by_id[u]+c*g.n());
            out.off.push_back(g.off[u]+c*g.dst.size());
        }
        for (int v:g.dst) out.dst.push_back(v+c*g.n());
    }
    out.off.push_back(out.dst.size());
    return out;
}
template<bool profile=false>
U64 row(const Graph& g,int u) {
    U64 value=0;
    const int end=g.off[u+1];
    for (int i=g.off[u];i<end;++i) {
        int v=g.dst[i],a=i+1,b=g.off[v],limit=g.off[v+1];
        while (a<end && b<limit) {
            if constexpr(profile) ++value;
            if (g.dst[a]<g.dst[b]) ++a;
            else if (g.dst[b]<g.dst[a]) ++b;
            else {
                if constexpr(!profile) ++value;
                ++a; ++b;
            }
        }
    }
    return value;
}
enum Method { Static, D1, D64, Cyclic, EdgeVolume, Suffix, Neighbor, Sample2, Full, Serial };
const char* names[]={"static","dynamic1","dynamic64","cyclic","edge","suffix","neighbor","sample2","full","serial"};
template<Method method>
U64 weight(const Graph& g,int u) {
    const U64 d=g.degree(u);
    U64 w=1+d;
    if constexpr(method==Suffix || method==Sample2 || method==Full) w+=d*(d-1)/2;
    if constexpr(method==Sample2) {
        for (int half=0;half<2;++half) {
            const int lo=half==0 ? 0 : d/2;
            const int hi=half==0 ? d/2 : d;
            if (hi>lo) {
                const int v=g.dst[g.off[u]+lo+(hi-lo)/2];
                w+=U64(hi-lo)*g.degree(v);
            }
        }
    }
    if constexpr(method==Neighbor || method==Full) {
        for (int i=g.off[u];i<g.off[u+1];++i) w+=g.degree(g.dst[i]);
    }
    return w;
}
template<Method method>
vector<int> cuts(const Graph& g,const vector<int>& order,int p) {
    const int n=g.n();
    vector<U64> prefix(n+1);
    for (int i=0;i<n;++i) prefix[i+1]=prefix[i]+weight<method>(g,order[i]);
    vector<int> cut(p+1);
    for (int t=1;t<p;++t) {
        const U64 target=(prefix.back()*t+p-1)/p;
        cut[t]=std::lower_bound(prefix.begin(),prefix.end(),target)-prefix.begin();
    }
    cut[p]=n;
    return cut;
}
vector<int> plan(const Graph& g,const vector<int>& ord,int p,Method m) {
    switch (m) {
        case EdgeVolume:return cuts<EdgeVolume>(g,ord,p);
        case Suffix:return cuts<Suffix>(g,ord,p);
        case Neighbor:return cuts<Neighbor>(g,ord,p);
        case Sample2:return cuts<Sample2>(g,ord,p);
        case Full:return cuts<Full>(g,ord,p);
        default:return {};
    }
}
U64 count(const Graph& g,const vector<int>& order,Method m,const vector<int>& cut) {
    U64 sum=0;
    const int n=g.n();
    if (m==Serial) {
        for(int u:order) sum+=row(g,u);
    } else if (m==Static) {
        #pragma omp parallel for schedule(static) reduction(+:sum)
        for (int i=0;i<n;++i) sum+=row(g,order[i]);
    } else if (m==Cyclic) {
        #pragma omp parallel for schedule(static,1) reduction(+:sum)
        for (int i=0;i<n;++i) sum+=row(g,order[i]);
    } else if (m==D1) {
        #pragma omp parallel for schedule(dynamic,1) reduction(+:sum)
        for (int i=0;i<n;++i) sum+=row(g,order[i]);
    } else if (m==D64) {
        #pragma omp parallel for schedule(dynamic,64) reduction(+:sum)
        for (int i=0;i<n;++i) sum+=row(g,order[i]);
    } else {
        #pragma omp parallel reduction(+:sum)
        {
            const int t=omp_get_thread_num();
            for (int i=cut[t];i<cut[t+1];++i) sum+=row(g,order[i]);
        }
    }
    return sum;
}
void verify_small() {
    std::mt19937 rng(83);
    for (int n=0;n<=24;++n) {
        vector<Edge> edges;
        vector<vector<int>> mat(n,vector<int>(n));
        for (int u=0;u<n;++u) {
            edges.emplace_back(u,u);
            for (int v=0;v<u;++v) {
                if(rng()%4!=0) continue;
                mat[u][v]=mat[v][u]=1;
                edges.emplace_back(u,v); edges.emplace_back(v,u); edges.emplace_back(u,v);
            }
        }
        U64 oracle=0;
        for (int u=0;u<n;++u) for (int v=0;v<u;++v) for (int w=0;w<v;++w)
            oracle+=mat[u][v]*mat[u][w]*mat[v][w];
        auto g=orient(edges);
        for (int m=Static;m<=Serial;++m) {
            auto mode=Method(m);
            if(count(g,g.by_id,mode,plan(g,g.by_id,omp_get_max_threads(),mode))!=oracle)
                throw std::runtime_error("small graph oracle mismatch");
        }
    }
}
int main(int argc,char**argv) {
    if (argc!=9) {
        std::cerr<<"usage: count edgefile graph order(id|rank) threads reps copies reference timing_csv\n";
        return 1;
    }
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("cannot open input");
    std::string name=argv[2], ordering=argv[3];
    const int p=std::stoi(argv[4]),reps=std::stoi(argv[5]),copies=std::stoi(argv[6]);
    const U64 reference=std::stoull(argv[7])*copies;
    omp_set_dynamic(0);
    omp_set_num_threads(p);
    vector<int> cpus(p,-1);
    #pragma omp parallel
    cpus.at(omp_get_thread_num())=sched_getcpu();
    if (std::set<int>(cpus.begin(),cpus.end()).size()!=size_t(p) || cpus[0]<0)
        throw std::runtime_error("affinity or team mismatch");
    verify_small();
    vector<Edge> edges; std::string line;
    while (std::getline(input,line)) {
        if(line.empty() || line[0]=='#') continue;
        int u,v; std::istringstream ss(line);
        if (!(ss>>u>>v)) throw std::runtime_error("bad edge");
        edges.emplace_back(u,v);
    }
    auto a=Clock::now();
    auto g=orient(std::move(edges));
    if (copies!=1) g=replicate(g,copies);
    auto b=Clock::now();
    if(ordering=="describe") {
        U64 probes=0, nonempty=0, target=0, estimate=0, absolute_error=0;
        for(int u=0;u<g.n();++u) {
            int d=g.degree(u);
            nonempty+=d>0;
            probes+=std::min(d,2);
            U64 base=weight<Suffix>(g,u);
            U64 exact=weight<Full>(g,u)-base;
            U64 sampled=weight<Sample2>(g,u)-base;
            target+=exact;
            estimate+=sampled;
            absolute_error+=std::max(sampled,exact)-std::min(sampled,exact);
        }
        std::cout<<name<<","<<g.n()<<","<<g.dst.size()<<","<<nonempty<<","<<probes<<","<<target<<","<<estimate<<","<<absolute_error<<"\n";
        return 0;
    }
    auto order=g.by_id;
    if (ordering=="rank") std::iota(order.begin(),order.end(),0);
    else if (ordering!="id") throw std::runtime_error("invalid order");
    std::cerr <<name<<" "<<ordering<<" p="<<p<<" copies="<<copies<<" n="<<g.n()<<" m="<<g.dst.size()<<" build_ms="<<ms(a,b)<<" cpus=";
    for(auto cpu:cpus) std::cerr<<cpu<<"/";
    std::cerr<<"\n";
    std::ofstream csv(argv[8],std::ios::app);
    if (!csv) throw std::runtime_error("cannot open CSV");
    csv<<std::fixed<<std::setprecision(6);
    vector<Method> modes={Static,D1,D64,Cyclic,EdgeVolume,Suffix,Neighbor,Sample2,Full};
    if (p==1) modes.push_back(Serial);
    std::mt19937 random(92711+p);
    for(int r=-1;r<reps;++r) {
        std::shuffle(modes.begin(),modes.end(),random);
        for(auto mode:modes) {
            auto start=Clock::now();
            auto cut=plan(g,order,p,mode);
            auto middle=Clock::now();
            U64 value=count(g,order,mode,cut);
            auto end=Clock::now();
            if (value!=reference) throw std::runtime_error("published count mismatch");
            if(r>=0) csv<<name<<","<<ordering<<","<<p<<","<<copies<<","<<r<<","<<names[mode]<<","<<g.n()<<","<<g.dst.size()<<","<<value<<","<<ms(start,middle)<<","<<ms(middle,end)<<","<<ms(start,end)<<"\n";
        }
    }
    // Deterministic diagnostic. It counts merge-loop iterations, not wall-clock cycles.
    if(p==8 && copies==1) {
        std::ofstream diag(std::string(argv[8])+".balance",std::ios::app);
        for(auto mode:{Static,Cyclic,EdgeVolume,Suffix,Neighbor,Sample2,Full}) {
            auto cut=plan(g,order,p,mode);
            if(mode==Static || mode==Cyclic) {
                cut.resize(p+1);
                for(int t=0;t<=p;++t) cut[t]=t*(g.n()/p)+std::min(t,g.n()%p);
            }
            for(int t=0;t<p;++t) {
                U64 comparisons=0;
                const int first=(mode==Cyclic ? t : cut[t]);
                const int limit=(mode==Cyclic ? g.n() : cut[t+1]);
                const int stride=(mode==Cyclic ? p : 1);
                for(int i=first;i<limit;i+=stride) comparisons+=row<true>(g,order[i]);
                diag<<name<<","<<ordering<<","<<names[mode]<<","<<t<<","<<first<<","<<limit<<","<<stride<<","<<comparisons<<"\n";
            }
        }
    }
    return 0;
}
