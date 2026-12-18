#pragma once
#include "features.hpp"
#include <array>
namespace team {
enum class Plan { id, degree, compact, implicit, forward };
using Basis=std::array<double,6>;
struct Prices {double direct,compact,implicit,forward;};

inline Basis construction(double n,double m,double h,int p) {
    // Some full-array and memory-stream work can reach bandwidth saturation.
    return {0.001*p,n/p,m/p,m*h/p,n,m};
}
inline Basis traversal(double n,double m,double z,double density,int p) {
    return {0.001*p,n/p,m*density/p,m*z*density*density/p,n*density,m*density};
}
inline double dot(const Basis& x,const Basis& y){
    double total=0;for(size_t i=0;i<x.size();++i)total+=x[i]*y[i];return total;
}
}
