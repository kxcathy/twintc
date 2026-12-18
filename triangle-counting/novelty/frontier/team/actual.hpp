#pragma once
// Include ../suffix/composed.hpp first. Changes only the direct price in the comparison.
#include "actual-coefficients.hpp"
namespace team {
inline Plan priced_plan(const Input& g,const Features& x,int p){
    const bool id=x.id_work<=4*x.degree_work;
    const auto costs=prices(g,x,p);
    const double n=(g.offset.size()-1)/1e6,m=g.columns.size()/1e6;
    double least=dot(traversal(n,m,id?x.id_work:x.degree_work,1.,p),replacementDirectCost);
    Plan best=id?Plan::id:Plan::degree;
    if(x.witness>=0.125 && costs.compact<least){best=Plan::compact;least=costs.compact;}
    if(x.adjacent>=0.125 && costs.implicit<least){best=Plan::implicit;least=costs.implicit;}
    if(x.adjacent>=0.125 && costs.forward<least)best=Plan::forward;
    return best;
}
inline U64 priced_count(const Input& g) {
    const auto n=g.offset.size()-1;
    if(n<=1024)return compact_direct::degree_count(g);
    const auto x=features(g);const auto plan=priced_plan(g,x,omp_get_max_threads());
    if(plan==Plan::degree)return compact_direct::degree_count(g);
    if(plan==Plan::id) {
        if(g.columns.size()<4*n && x.degree_work<=2.)return fused_count<false>(g);
        return suffix_view::count<true>(g);
    }
    return execute(g,plan);
}
}
