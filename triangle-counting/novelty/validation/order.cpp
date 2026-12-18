// Paired experiment with actual one-shot timings from sorted symmetric CSR.
#define main large_validation_main
#include "large.cpp"
#undef main
#include <array>

Input relabel(const Input& a,int seed) {
    const int n=a.offset.size()-1;
    vector<int> pm(n); std::iota(pm.begin(),pm.end(),0);
    std::mt19937 gen(seed); std::shuffle(pm.begin(),pm.end(),gen);
    Input out{vector<int>(n+1),vector<int>(a.columns.size())};
    for(int u=0;u<n;++u) out.offset[pm[u]+1]=a.offset[u+1]-a.offset[u];
    std::partial_sum(out.offset.begin(),out.offset.end(),out.offset.begin());
    #pragma omp parallel for schedule(dynamic,128)
    for(int u=0;u<n;++u) {
        int k=out.offset[pm[u]];
        for(int e=a.offset[u];e<a.offset[u+1];++e) out.columns[k++]=pm[a.columns[e]];
        std::sort(out.columns.begin()+out.offset[pm[u]],out.columns.begin()+k);
    }
    return out;
}

// Stable counting sort by anchor followed by stable counting sort by degree.
Graph anchored_csr(const Input& g, bool anchor) {
    if(!anchor) return ranked_csr(g);
    const int n=g.offset.size()-1;
    vector<int> next(n+1), sorted(n), degree_next(n+1), rank(n), order(n);
    auto key=[&](int u){
        return g.offset[u]==g.offset[u+1] ? u : std::min(u,g.columns[g.offset[u]]);
    };
    for(int u=0;u<n;++u) {++next[key(u)+1];++degree_next[g.offset[u+1]-g.offset[u]+1];}
    std::partial_sum(next.begin(),next.end(),next.begin());
    std::partial_sum(degree_next.begin(),degree_next.end(),degree_next.begin());
    for(int u=0;u<n;++u) sorted[next[key(u)]++]=u;
    for(int u:sorted) {
        const int r=degree_next[g.offset[u+1]-g.offset[u]]++;
        rank[u]=r;order[r]=u;
    }
    Graph out{vector<int>(n+1),vector<int>(g.columns.size()/2),{}};
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i) {
        int u=order[i],d=0;
        for(int j=g.offset[u];j<g.offset[u+1];++j) d+=rank[g.columns[j]]>i;
        out.off[i+1]=d;
    }
    std::partial_sum(out.off.begin(),out.off.end(),out.off.begin());
    #pragma omp parallel for schedule(dynamic,128)
    for(int i=0;i<n;++i) {
        int u=order[i],j=out.off[i];
        for(int k=g.offset[u];k<g.offset[u+1];++k) {
            int v=rank[g.columns[k]];if(v>i)out.dst[j++]=v;
        }
        std::sort(out.dst.begin()+out.off[i],out.dst.begin()+j);
    }
    return out;
}

int main(int argc,char**argv) {
    if(argc!=8) throw std::runtime_error("order graph.mtx name gold cores permutation_seed process_seed reps");
    omp_set_dynamic(0);omp_set_num_threads(std::stoi(argv[4]));
    const int p=std::stoi(argv[4]), permutation=std::stoi(argv[5]),seed=std::stoi(argv[6]);
    const U64 gold=std::stoull(argv[3]);
    auto raw=read_matrix(argv[1]);
    if(permutation) raw=relabel(raw,permutation);
    std::mt19937 gen(seed);vector<int> modes={0,1,2,3};
    std::cout<<std::fixed<<std::setprecision(5);
    for(int rep=-1;rep<std::stoi(argv[7]);++rep) {
        std::shuffle(modes.begin(),modes.end(),gen);
        for(int mode:modes) {
            const bool anchor=mode>=2, reuse=mode%2;
            const auto t=Clock::now();
            auto g=anchored_csr(raw,anchor);auto orient_end=Clock::now();
            MarkStorage store(p,g.n());auto start=Clock::now();
            Config cfg{"",reuse?Kind::PivotMark:Kind::BlockMark,32,8};
            U64 result=reuse?blocked<true,true>(g,cfg,store):blocked<false,true>(g,cfg,store);
            const auto end=Clock::now();
            if(result!=gold)throw std::runtime_error("wrong answer");
            if(rep>=0) std::cout<<argv[2]<<','<<p<<','<<permutation<<','<<seed<<','<<rep<<','<<(anchor?"min":"id")<<','<<(reuse?"pivot":"plain")<<','<<result<<','<<ms(t,orient_end)<<','<<ms(start,end)<<','<<ms(t,end)<<std::endl;
        }
    }
}
