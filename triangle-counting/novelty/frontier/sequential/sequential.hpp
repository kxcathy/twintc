#pragma once
// Include runs/policy.cpp before this header.
#include "sample.hpp"
#include <array>
#include <cmath>

namespace sequential {
enum class Policy { original, guarded, plain, cautious, fixed, direct, compact };

struct Decision {
    Route route;
    int blocks;
    double initial_score;
    double score;
    double margin;
};

inline Decision choose(const Input& graph, uint32_t seed, Policy policy) {
    if (graph.offset.size()<=1025) return {Route::degree,0,0,0,0};
    const Estimate first = seed==7919 ? estimate(graph) : sample_block(graph,seed);
    const double initial=first.duplicate*first.deg_work;
    const bool near=first.duplicate>=0.10 && initial>=4.5 && initial<=7.5;
    const bool adaptive=policy==Policy::cautious || policy==Policy::plain;
    if (policy==Policy::fixed || (adaptive && near)) {
        double duplicate=first.duplicate, work=first.deg_work;
        std::array<double,4> scores{initial,0,0,0};
        for (unsigned j=1;j<scores.size();++j) {
            const auto sample=sample_block(graph,seed+uint32_t(0x9e3779b9u*j));
            duplicate+=sample.duplicate;
            work+=sample.deg_work;
            scores[j]=sample.duplicate*sample.deg_work;
        }
        const double score=duplicate*work/16.0;
        double margin=0;
        if (policy==Policy::cautious) {
            const double mean=std::accumulate(scores.begin(),scores.end(),0.0)/4.0;
            for (double x:scores) margin+=(x-mean)*(x-mean);
            margin=std::sqrt(margin/12.0);
        }
        bool contract=duplicate>=0.5 &&
                      (policy==Policy::cautious ? score>6.0+margin : score>=6.0);
        return {contract ? Route::quotient : decide(first,false),4,initial,score,margin};
    }
    Route route=decide(first);
    if(policy==Policy::guarded && initial<6.5) route=decide(first,false);
    if(policy==Policy::direct) route=decide(first,false);
    if(policy==Policy::compact) route=Route::quotient;
    return {route,1,initial,initial,0};
}

inline U64 count(const Input& graph,uint32_t seed=7919,Policy policy=Policy::cautious) {
    if(policy==Policy::original && seed==7919) return policy_count(graph);
    const auto choice=choose(graph,seed,policy);
    if(choice.route==Route::view) return view_count(graph);
    if(choice.route==Route::degree) return direct_count<false>(direct_forward(graph));
    auto partition=scan_repair(graph);
    return compact_owner<false>(graph,partition);
}
}
