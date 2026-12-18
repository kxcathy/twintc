#pragma once
// Include ../runs/policy.cpp before this interface.
#include "implicit.hpp"
#include "model.hpp"
#include "coefficients.hpp"
namespace team {
inline Prices prices(const Input& g,const Features& x,int p){
    const double n=(g.offset.size()-1)/1e6,m=g.columns.size()/1e6;
    const bool id=x.id_work<=4*x.degree_work;
    const auto run=traversal(n,m,x.id_work,1.-x.adjacent,p);
    const double build=dot(construction(n,m,x.adjacent,p),adjBuildCost);
    return {dot(traversal(n,m,id?x.id_work:x.degree_work,1.,p),directCost),
            dot(construction(n,m,x.witness,p),compactBuildCost)+dot(traversal(n,m,x.degree_work,1.-x.witness,p),compactCost),
            build+dot(run,implicitCost),build+dot(run,forwardCost)};
}
inline Plan choose(const Input& g,const Features& x,int p) {
    const auto t=prices(g,x,p);
    Plan best=x.id_work<=4*x.degree_work ? Plan::id : Plan::degree;
    double least=t.direct;
    if(x.witness>=0.125 && t.compact<least){least=t.compact;best=Plan::compact;}
    if(x.adjacent>=0.125){
        if(t.implicit<least){least=t.implicit;best=Plan::implicit;}
        if(t.forward<least)best=Plan::forward;
    }
    return best;
}
inline U64 execute(const Input& g,Plan plan){
    if(plan==Plan::id)return view_count(g);
    if(plan==Plan::degree)return direct_count<false>(direct_forward(g));
    if(plan==Plan::implicit)return run_implicit<false>(g);
    if(plan==Plan::forward)return run_forward(g);
    auto q=scan_repair(g);return compact_owner<false>(g,q);
}
inline U64 count(const Input& g){
    if(g.offset.size()<=1025)return direct_count<false>(direct_forward(g));
    return execute(g,choose(g,features(g),omp_get_max_threads()));
}
inline const char* name(Plan p){
    switch(p){
        case Plan::id:return "id";
        case Plan::degree:return "degree";
        case Plan::compact:return "compact";
        case Plan::implicit:return "implicit";
        case Plan::forward:return "forward";
    }
    throw std::runtime_error("unknown plan");
}
}
