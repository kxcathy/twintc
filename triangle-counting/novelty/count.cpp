// Exact one-shot counter from symmetric Matrix Market input.
#include "frontier/runs/policy.cpp"
#include "frontier/sparse/sparse.hpp"
#include "frontier/sequential/sequential.hpp"
#include "frontier/suffix/composed.hpp"
#include "frontier/team/actual.hpp"
#include "frontier/stencil/displacement.hpp"
int main(int argc,char**argv) {
    const std::string mode=argc==4 ? argv[3] : "";
    if((argc!=3 && argc!=4) || (argc==4 && mode!="--sparse" && mode!="--sequential" && mode!="--team" && mode!="--displacement")) {
        std::cerr<<"usage: triangle-count graph.mtx threads [--team|--displacement|--sparse|--sequential]\n";
        return 2;
    }
    try {
        const int workers=std::stoi(argv[2]);
        if(workers<1)throw std::invalid_argument("threads must be positive");
        omp_set_dynamic(0);
        omp_set_num_threads(workers);
        const auto input=read_matrix(argv[1]);
        U64 count;
        if(mode=="--team") count=team::priced_count(input);
        else if(mode=="--displacement") count=displacement::policy(input);
        else if(mode=="--sequential") count=sequential::count(input);
        else if(mode=="--sparse") count=sparse_policy<false>(input);
        else count=policy_count(input);
        std::cout<<count<<'\n';
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
