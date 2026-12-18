#include "elect.cpp"
#include "policy.cpp"
#include "factors.hpp"

int main(int argc,char**argv) {
    if(argc!=8)throw std::runtime_error("bench matrix graph gold perm seed reps workers");
    int p=std::stoi(argv[7]);omp_set_dynamic(0);omp_set_num_threads(p);
    auto g=read_matrix(argv[1]);const int perm=std::stoi(argv[4]);
    if(perm)g=relabel(g,perm);
    U64 target=std::stoull(argv[3]);std::mt19937 rng(std::stoi(argv[5]));
    std::vector<std::string> modes={"interval","scan-entries","id-view","direct","repair"};
    if(std::getenv("RUN_OWNER")) modes={"owner","own-deg","sparse-direct","id-view","direct","repair"};
    if(std::getenv("RUN_COMPACT")) modes={"compact","compact-original","unlimited-compact","repair","sparse-direct","id-view","direct"};
    if(std::getenv("RUN_BATCH")) modes={"batch-id","batch-reverse","batch-degree","id-view","direct","compact","compact-original"};
    if(std::getenv("RUN_ELECT")) modes={"compact","unlimited-compact","elect","chain","full-table","direct"};
    if(std::getenv("RUN_FINAL")) modes={"policy","never","fraction","repair","compact","unlimited-compact","id-view","direct"};
    if(std::getenv("RUN_FACTOR")) modes={"reserve-local","reserve-edges","tight-local","tight-edges"};
    if(std::getenv("RUN_FEATURES")) {
        auto x=estimate(g);auto c=intervals(g);
        std::cout<<argv[2]<<','<<perm<<','<<x.duplicate<<','<<x.lift<<','<<x.id_work<<','<<x.deg_work<<','<<c.start.size()-1<<'\n';
        return 0;
    }
    for(int rep=-1;rep<std::stoi(argv[6]);++rep) {
        std::shuffle(modes.begin(),modes.end(),rng);
        for(const auto& mode:modes) {
            auto t=Clock::now();U64 ans=0;
            if(mode=="policy" || mode=="never" || mode=="fraction")ans=policy_count(g,mode!="never",mode=="fraction");
            else if(mode=="reserve-local" || mode=="reserve-edges" || mode=="tight-local" || mode=="tight-edges") {
                auto c=scan_repair(g);
                if(mode=="reserve-local")ans=factorial_count<false,false,false>(g,c);
                else if(mode=="reserve-edges")ans=factorial_count<false,false,true>(g,c);
                else if(mode=="tight-local")ans=factorial_count<false,true,false>(g,c);
                else ans=factorial_count<false,true,true>(g,c);
            }
            else if(mode=="interval")ans=interval_count<true>(g);
            else if(mode=="scan-entries")ans=interval_count<false>(g);
            else if(mode=="id-view")ans=view_count(g);
            else if(mode=="direct")ans=direct_count<false>(direct_forward(g));
            else if(mode=="compact" || mode=="compact-original" || mode=="unlimited-compact") {
                auto c=mode=="unlimited-compact"?local_classes(g,int(g.offset.size())-1,int(g.offset.size())):scan_repair(g);
                ans=mode=="compact-original"?compact_owner<true>(g,c):compact_owner<false>(g,c);
            }
            else if(mode.rfind("batch-",0)==0)ans=batched(g,mode=="batch-degree",mode=="batch-reverse");
            else if(mode=="elect" || mode=="chain" || mode=="full-table"){
                auto c=mode=="elect"?elect_classes(g):(mode=="chain"?chain_classes(g):table_classes(g));
                ans=compact_owner<false>(g,c);
            }
            else if(mode=="owner")ans=mapped(g);
            else if(mode=="own-deg")ans=mapped(g,true);
            else if(mode=="sparse-direct")ans=owner_count<false,false>(g,nullptr);
            else ans=full_count(g);
            auto e=Clock::now();
            if(ans!=target)throw std::runtime_error(mode+" incorrect "+std::to_string(ans));
            if(rep>=0)std::cout<<argv[2]<<','<<perm<<','<<argv[5]<<','<<rep<<','<<p<<','<<mode<<','<<ans<<','<<ms(t,e)<<std::endl;
        }
    }
}
