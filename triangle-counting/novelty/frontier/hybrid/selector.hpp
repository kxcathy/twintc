#pragma once
#include "coefficients.hpp"
template<size_t N> double predict(const std::array<double,N>& weights,const std::array<double,N>& basis){
    return std::inner_product(weights.begin(),weights.end(),basis.begin(),0.);
}
struct RoutePrice {double host,hybrid;};
inline RoutePrice route_price(const Input& g,const team::Features& x,const Geometry& y,int workers){
    const double n=(g.offset.size()-1)/1e6,m=g.columns.size()/1e6,p=workers;
    const double d=1-(x.adjacent+y.adjacent)/2;
    const double spill=std::max(0.,m+n-25.*1024*1024/4e6);
    const double z=x.id_work;
    const auto cost=team::prices(g,x,workers);
    auto direct=team::traversal(n,m,x.id_work<=4*x.degree_work?x.id_work:x.degree_work,1,workers);
    double prior=team::dot(direct,team::replacementDirectCost);
    if(x.witness>=.125)prior=std::min(prior,cost.compact);
    if(x.adjacent>=.125)prior=std::min({prior,cost.implicit,cost.forward});
    const double host=predict(cpuPrice,{1,n/p,m/p,n*d/p,m*z*d*d/p,spill/p,n*y.spread*d/p,prior});
    const double build=predict(buildPrice,{1,n/p,m/p,n*d/p,m*d*d/p,spill/p,n*y.spread*d/p});
    const double tail=y.tail/128;
    const double device=predict(devicePrice,{1,n*d,m*d*d,m*z*d*d*d,m*d*d*tail*tail});
    return {host,build+device};
}
inline bool admit(const Input& g,const team::Features& x,int p){
    // Fit at one team size. Other teams use the independently calibrated CPU policy.
    if(p!=8 || x.adjacent<.125)return false;
    auto first=route_price(g,x,{0,0,x.adjacent},p);
    if(first.hybrid>1.35*first.host)return false;
    auto refined=route_price(g,x,geometry(g),p);
    return refined.hybrid<refined.host;
}
