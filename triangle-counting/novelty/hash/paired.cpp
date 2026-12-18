// Direct common-process test of the three discovery engines and an uncompressed count.
#include "local-helpers.hpp"
#define TC_HAS_QUOTIENT
#define TC_TABLE_NO_MAIN
#include "hash.cpp"

int main(int argc,char**argv) {
    if(argc!=7) throw std::runtime_error("paired graph name gold p seed permutation");
    const U64 gold=std::stoull(argv[3]);
    const int p=std::stoi(argv[4]),seed=std::stoi(argv[5]),perm=std::stoi(argv[6]);
    omp_set_dynamic(0);omp_set_num_threads(p);
    auto g=read_matrix(argv[1]);
    if(perm) g=relabel(g,perm);
    vector<int> modes={0,1,2,3,4};
    const char* names[]={"direct","scan2","table","sorted","cap32"};
    std::mt19937 gen(seed);
    for(int r=-1;r<3;++r) {
        std::shuffle(modes.begin(),modes.end(),gen);
        for(int mode:modes) {
            auto t=Clock::now(),after=t;
            int n=g.offset.size()-1,edges=g.columns.size()/2,roots=n;U64 answer;
            if(!mode) answer=direct_count<false>(direct_forward(g));
            else {
                Classes c;
                if(mode==2)c=table_classes(g);
                else if(mode==3)c=find_classes(g);
                else c=local_classes(g, mode==4?32:n,2);
                roots=count_roots(c);after=Clock::now();
                if(roots==n) answer=direct_count<false>(direct_forward(g));
                else {
                    auto q=contract(g,c);edges=q.dst.size();
                    auto parts=count_classes(q);answer=std::accumulate(parts.begin(),parts.end(),U64(0));
                }
            }
            auto e=Clock::now();
            if(answer!=gold) throw std::runtime_error("incorrect compared with independent oracle");
            if(r>=0)std::cout<<argv[2]<<','<<perm<<','<<p<<','<<seed<<','<<r<<','<<names[mode]<<','<<roots<<','<<edges<<','<<answer<<','<<ms(t,after)<<','<<ms(t,e)<<std::endl;
        }
    }
}
