#pragma once
#include "../team/team.hpp"
#include "suffix.hpp"
#include "direct.hpp"
#include "../sparse/sparse.hpp"

namespace composed {
inline U64 count(const Input& g) {
    const auto n=g.offset.size()-1;
    if(n<=1024)return compact_direct::degree_count(g);
    const auto x=team::features(g);
    const auto plan=team::choose(g,x,omp_get_max_threads());
    if(plan==team::Plan::degree)return compact_direct::degree_count(g);
    if(plan==team::Plan::id) {
        if(g.columns.size()<4ULL*n && x.degree_work<=2.)
            return fused_count<false>(g);
        return suffix_view::count<true>(g);
    }
    return team::execute(g,plan);
}
}
