#include "../runs/policy.cpp"
#include "../sequential/input.hpp"
#include "../suffix/composed.hpp"
#include "../team/actual.hpp"
#include "builder.hpp"
#include <iomanip>
#include <fstream>

// Reuse the sampled features if the new policy declines GPU contraction.
inline U64 base(const Input& g,const team::Features& f,int p){
    auto plan=team::priced_plan(g,f,p);
    if(plan==team::Plan::degree)return compact_direct::degree_count(g);
    if(plan==team::Plan::id){
        if(g.columns.size()<4ULL*(g.offset.size()-1) && f.degree_work<=2)return fused_count<false>(g);
        return suffix_view::count<true>(g);
    }
    return team::execute(g,plan);
}
#include "geometry.hpp"
#include "selector.hpp"
U64 run(const Input& g,const std::string& mode,Phases& s){
    int n=g.offset.size()-1,arcs=g.columns.size();
    if(mode=="original"){s.route="original";return policy_count(g);}
    if(mode=="cpu"){s.route="cpu";return team::priced_count(g);}
    if(mode=="raw" || mode=="raw_runs"){s.route=mode=="raw"?"raw":"raw_runs";return gpu_raw(g.offset.data(),n,g.columns.data(),arcs,mode=="raw_runs",s);}
    if(mode=="packed_cpu")return hybrid::weighted_cpu(g,s);
    if(mode=="oriented_gpu")return hybrid::oriented_gpu(g,s);
    if(mode=="hybrid")return hybrid::weighted(g,s);
    if(mode=="selected"){
        if(n<=1024){s.route="cpu";return compact_direct::degree_count(g);}
        auto start=Clock::now();auto x=team::features(g);bool take=admit(g,x,omp_get_max_threads());
        s.select_ms=ms(start,Clock::now());
        if(take)return hybrid::weighted(g,s);
        s.route="cpu";return base(g,x,omp_get_max_threads());
    }
    throw std::runtime_error("unknown mode");
}
int main(int argc,char** argv){
    if(argc==3){
        omp_set_dynamic(0);std::string path=argv[1];
        auto g=path.size()>=4 && path.substr(path.size()-4)==".mtx"?read_matrix(argv[1]):load(argv[1]);
        if(std::string(argv[2])=="geometry"){auto h=geometry(g);std::cout<<h.spread<<','<<h.tail<<','<<h.adjacent<<'\n';return 0;}
        Phases s;
        auto answer=run(g,argv[2],s);std::cout<<answer<<"\n";return 0;
    }
    if(argc!=7){std::cerr<<"bench graph-name graph.sg gold process rounds mode\n";return 2;}
    auto g=load(argv[2]);U64 gold=std::stoull(argv[3]);int block=std::stoi(argv[4]),rounds=std::stoi(argv[5]);
    omp_set_dynamic(0);omp_set_num_threads(8);warm_cuda();
    auto x=team::features(g);
    std::mt19937 rng(7311+block*1013);std::vector<std::string> methods={"cpu","hybrid","raw","raw_runs","selected","packed_cpu","oriented_gpu","original"};
    if(std::string(argv[6])=="pilot")methods={"cpu","hybrid","raw"};
    std::cout<<std::setprecision(10);
    for(int rep=-1;rep<rounds;++rep){
        std::shuffle(methods.begin(),methods.end(),rng);
        for(auto& m:methods){
            Phases s;auto a=Clock::now();auto answer=run(g,m,s);auto b=Clock::now();
            if(answer!=gold)throw std::runtime_error(std::string(argv[1])+" "+m+" count "+std::to_string(answer)+" vs "+std::to_string(gold));
            if(rep>=0)std::cout<<argv[1]<<','<<block<<','<<rep<<','<<m<<','<<s.route<<','<<answer<<','<<ms(a,b)<<','<<s.select_ms<<','<<s.build_ms<<','<<s.upload_ms<<','<<s.kernel_return_ms<<','<<s.cleanup_ms<<','<<s.transfer_bytes<<','<<s.classes<<','<<s.forward_edges<<','<<g.offset.size()-1<<','<<g.columns.size()<<','<<x.adjacent<<','<<x.witness<<','<<x.id_work<<','<<x.degree_work<<'\n';
        }
    }
}
