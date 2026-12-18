#pragma once
#include "model.hpp"
#include "limit.hpp"
#include <array>
#include <cmath>

namespace cost_rule {
struct Features {
    std::array<double,5> build;
    std::array<double,3> compute;
    double old_bytes, new_bytes;
};

inline Features features(const Input& graph, const placement::Sample& s) {
    double n=graph.offset.size()-1, m=graph.columns.size();
    double q=n ? std::clamp(n*s.head_ratio,1.,n) : 0.;
    double e=std::clamp(m*s.arc_ratio/2.,0.,m/2.);
    double old_bytes=4*(2*q+1+e);
    // 1,024 is the largest possible class in a packing tile. Debit an
    // explicit table if a 32-bit row descriptor could be too small.
    double new_bytes=4*(q+1)+(q<=65536?2:4)*e+(e>=4194304?4*q:0);
    return {{1,n/1e6,m/1e6,q/1e6,e/1e6},
            {1,e/1e6,m*s.id_work*std::pow(s.arc_ratio,1.5)/1e6},
            old_bytes,new_bytes};
}

template<size_t N>
double dot(const std::array<double,N>& a,const std::array<double,N>& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}

struct Price {
    double old_bytes,new_bytes,old_build,new_build,old_transfer,new_transfer,compute,cpu,old_gpu,new_gpu,matched_transfer,matched_gpu;
    const char* route;
};

inline double transfer(double bytes, const std::array<double,3>& model) {
    const double mb=bytes/1e6;
    return model[0]+model[1]*std::min(mb,0.131072)+model[2]*std::max(0.,mb-0.131072);
}

inline double bounded_transfer(double bytes, const std::array<double,4>& model) {
    const bool fits=bytes<=small_limit::capacity-8;
    const int i=fits?0:2;
    return model[i]+bytes/1e6*model[i+1];
}

inline Price predict(const Features& f, double prior_cpu, double selection_ms) {
    using namespace small_model;
    Price p{};
    p.old_bytes=f.old_bytes; p.new_bytes=f.new_bytes;
    p.old_build=dot(f.build,old_build); p.new_build=dot(f.build,new_build);
    p.old_transfer=transfer(f.old_bytes,old_transfer);
    p.new_transfer=bounded_transfer(f.new_bytes,new_transfer);
    p.matched_transfer=bounded_transfer(f.old_bytes,new_transfer);
    p.compute=dot(f.compute,compute);
    p.cpu=selection_ms+cpu_scale*prior_cpu;
    p.old_gpu=selection_ms+p.old_build+p.old_transfer+p.compute;
    p.new_gpu=selection_ms+p.new_build+p.new_transfer+p.compute;
    p.matched_gpu=selection_ms+p.old_build+p.matched_transfer+p.compute;
    const double incumbent=std::min(p.old_gpu,p.matched_gpu);
    p.route=p.new_gpu<=0.95*incumbent && p.new_gpu<p.cpu ? "new_gpu" :
            incumbent>=p.cpu ? "native" : p.old_gpu<=p.matched_gpu ? "old_gpu" : "weighted_fast";
    return p;
}
}
