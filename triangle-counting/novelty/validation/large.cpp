// Benchmark the frozen pivot rule on independently acquired Matrix Market graphs.
// build.sh generates pivot-kernel.hpp from the reviewed implementation above main().
#include "pivot-kernel.hpp"
#include <cstdio>
#include <cstring>

struct Input {
    vector<int> offset, columns;
};

Input read_matrix(const char* path) {
    FILE* file = std::fopen(path, "r");
    if (!file) throw std::runtime_error("cannot open Matrix Market graph");
    char buffer[4096];
    if (!std::fgets(buffer, sizeof(buffer), file) ||
        !std::strstr(buffer, "coordinate pattern symmetric"))
        throw std::runtime_error("expected symmetric pattern matrix");
    do {
        if (!std::fgets(buffer, sizeof(buffer), file))
            throw std::runtime_error("missing dimensions");
    } while (buffer[0] == '%');
    int n, cols, m;
    if (std::sscanf(buffer, "%d%d%d", &n, &cols, &m) != 3 || n != cols || m < 0)
        throw std::runtime_error("invalid dimensions");
    vector<Edge> edges;
    edges.reserve(m);
    Input input{vector<int>(n+1), vector<int>(2*m)};
    for(int i=0; i<m; ++i) {
        int u, v;
        if (std::fscanf(file, "%d%d", &u, &v) != 2 || u<=0 || v<=0 || u>n || v>n || u==v)
            throw std::runtime_error("invalid undirected input edge");
        edges.emplace_back(--u, --v);
        ++input.offset[u+1]; ++input.offset[v+1];
    }
    std::fclose(file);
    std::partial_sum(input.offset.begin(),input.offset.end(),input.offset.begin());
    auto cursor=input.offset;
    for(auto [u,v]:edges) {
        input.columns[cursor[u]++]=v; input.columns[cursor[v]++]=u;
    }
    for(int u=0;u<n;++u) {
        auto lo=input.columns.begin()+input.offset[u],hi=input.columns.begin()+input.offset[u+1];
        std::sort(lo,hi);
        if(std::adjacent_find(lo,hi)!=hi) throw std::runtime_error("duplicate edge");
    }
    return input;
}

Graph ranked_csr(const Input& g) {
    const int n=int(g.offset.size())-1;
    vector<int> starts(n+1), order(n), rank(n);
    for(int u=0;u<n;++u) ++starts[g.offset[u+1]-g.offset[u]+1];
    std::partial_sum(starts.begin(),starts.end(),starts.begin());
    for(int u=0;u<n;++u) {
        int pos=starts[g.offset[u+1]-g.offset[u]]++;
        rank[u]=pos; order[pos]=u;
    }
    Graph dag{vector<int>(n+1),vector<int>(g.columns.size()/2),{}};
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i) {
        int u=order[i], degree=0;
        for(int j=g.offset[u];j<g.offset[u+1];++j) degree+=rank[g.columns[j]]>i;
        dag.off[i+1]=degree;
    }
    std::partial_sum(dag.off.begin(),dag.off.end(),dag.off.begin());
    #pragma omp parallel for schedule(dynamic,128)
    for(int i=0;i<n;++i) {
        int u=order[i], j=dag.off[i];
        for(int k=g.offset[u];k<g.offset[u+1];++k) {
            int v=rank[g.columns[k]];
            if(v>i) dag.dst[j++]=v;
        }
        std::sort(dag.dst.begin()+dag.off[i],dag.dst.begin()+j);
    }
    return dag;
}

struct Words {
    vector<int> off, ids;
    vector<U64> masks;
};

Words word_index(const Graph& g) {
    Words out{vector<int>(g.n()+1),{},{}};
    #pragma omp parallel for schedule(static)
    for(int u=0;u<g.n();++u) {
        int prev=-1, num=0;
        for(int i=g.off[u];i<g.off[u+1];++i) {
            const int id=g.dst[i]/64;
            num+=id!=prev; prev=id;
        }
        out.off[u+1]=num;
    }
    std::partial_sum(out.off.begin(),out.off.end(),out.off.begin());
    out.ids.resize(out.off.back()); out.masks.resize(out.off.back());
    #pragma omp parallel for schedule(static)
    for(int u=0;u<g.n();++u) {
        int prev=-1,j=out.off[u]-1;
        for(int i=g.off[u];i<g.off[u+1];++i) {
            int v=g.dst[i], id=v/64;
            if(id!=prev) { out.ids[++j]=id; prev=id; }
            out.masks[j]|=U64(1)<<(v%64);
        }
    }
    return out;
}

U64 word_prefix(const Graph& g,const Words& w,int u,int stop,vector<U64>& bits) {
    if(stop==g.off[u] || g.degree(u)<2) return 0;
    for(int j=w.off[u];j<w.off[u+1];++j) bits[w.ids[j]]=w.masks[j];
    U64 sum=0;
    for(int i=g.off[u];i<std::min(stop,g.off[u+1]-1);++i) {
        int v=g.dst[i];
        for(int j=w.off[v];j<w.off[v+1];++j)
            sum+=__builtin_popcountll(bits[w.ids[j]] & w.masks[j]);
    }
    for(int j=w.off[u];j<w.off[u+1];++j) bits[w.ids[j]]=0;
    return sum;
}

template<bool use_pivot>
U64 run_words(const Graph& g,const Words& w, MarkStorage& workers) {
    U64 total=0;
    #pragma omp parallel reduction(+:total)
    {
        U64 saved[32];
        auto& bits=workers.bits[omp_get_thread_num()];
        #pragma omp for schedule(dynamic,1)
        for(int lo=0;lo<g.n();lo+=32) {
            int end=std::min(lo+32,g.n());
            for(int u=end-1;u>=lo;--u) {
                int pos=-1;
                if constexpr(use_pivot) pos=match_pivot(g,u,end,8);
                U64 value=word_prefix(g,w,u,pos<0?g.off[u+1]:pos,bits);
                if constexpr(use_pivot) {
                    if(pos>=0) { int v=g.dst[pos]; value+=g.degree(v)+saved[v-lo]; }
                    saved[u-lo]=value;
                }
                total+=value;
            }
        }
    }
    return total;
}

void write_metis(const Input& g,const char* outpath) {
    FILE* f=std::fopen(outpath,"w");
    if(!f) throw std::runtime_error("metis output");
    std::fprintf(f,"%zu %zu\n",g.offset.size()-1,g.columns.size()/2);
    for(size_t u=0;u+1<g.offset.size();++u) {
        for(int i=g.offset[u];i<g.offset[u+1];++i) std::fprintf(f,"%d ",g.columns[i]+1);
        std::fputc('\n',f);
    }
    std::fclose(f);
}

int main(int argc,char** argv) {
    if(argc<4) throw std::runtime_error("large input.mtx metis output | bench name oracle threads reps seed");
    auto raw=read_matrix(argv[1]);
    if(std::string(argv[2])=="metis") { write_metis(raw,argv[3]); return 0; }
    if(argc!=8 || std::string(argv[2])!="bench") throw std::runtime_error("invalid command");
    U64 gold=std::stoull(argv[4]); int p=std::stoi(argv[5]),reps=std::stoi(argv[6]),seed=std::stoi(argv[7]);
    omp_set_dynamic(0); omp_set_num_threads(p);
    std::mt19937 rng(seed);
    std::cout<<std::fixed<<std::setprecision(5);
    for(int rep=-1;rep<reps;++rep) {
        const auto t0=Clock::now(); Graph g=ranked_csr(raw); const auto t1=Clock::now();
        MarkStorage store(p,g.n()); const auto t2=Clock::now();
        Words w=word_index(g); const auto t3=Clock::now();
        vector<int> modes={0,1,2,3,4,5};
        std::shuffle(modes.begin(),modes.end(),rng);
        const char* labels[]={"mark-cyclic","mark-d64","block-mark","pivot-mark","block-word","pivot-word"};
        for(int mode:modes) {
            const auto begin=Clock::now(); U64 value=0;
            switch(mode) {
                case 0:value=mark_all<true,false>(g,store);break;
                case 1:value=mark_all<false,false>(g,store);break;
                case 2:value=blocked<false,true>(g,{"mark",Kind::BlockMark,32,0},store);break;
                case 3:value=blocked<true,true>(g,{"pivot",Kind::PivotMark,32,8},store);break;
                case 4:value=run_words<false>(g,w,store);break;
                case 5:value=run_words<true>(g,w,store);break;
            }
            const auto end=Clock::now();
            if(value!=gold) throw std::runtime_error("count differs from independent reference");
            if(rep>=0) std::cout<<argv[3]<<','<<p<<','<<seed<<','<<rep<<','<<labels[mode]<<','<<value<<','<<ms(t0,t1)<<','<<ms(t1,t2)<<','<<ms(t2,t3)<<','<<ms(begin,end)<<std::endl;
        }
    }
    return 0;
}
