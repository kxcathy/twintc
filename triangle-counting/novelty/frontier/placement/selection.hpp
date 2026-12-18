#pragma once
#include "coefficients.hpp"
namespace placement {
// In a simple complete join of two classes of widths a,b, every scalar arc
// contributes 1/(a*b) to its quotient arc. Short runs are measured exactly;
// the cap bounds the sampling cost and affects predictions only.
inline int width_estimate(const Input& g,int v) {
    int n=int(g.offset.size())-1,lo=v,hi=v+1,tile=v/hybrid::tile_size;
    while(hi<std::min(n,(tile+1)*hybrid::tile_size) && hi-lo<8 && hybrid::twins(g,hi-1)) ++hi;
    while(lo>tile*hybrid::tile_size && hi-lo<8 && hybrid::twins(g,lo-1)) --lo;
    return hi-lo;
}
struct Sample {
    double arc_ratio=0,head_ratio=0,id_work=0,rank_work=0,span=0;
    int max_degree=0;
};
inline Sample sample(const Input& g) {
    const int n=int(g.offset.size())-1, m=g.columns.size(), k=std::min(64,m);
    if(!k)return {};
    double arc_ratio=0,head_ratio=0,id_work=0,rank_work=0,span=0;
    int max_degree=0;
    #pragma omp parallel for schedule(static) reduction(+:arc_ratio,head_ratio,id_work,rank_work,span) reduction(max:max_degree)
    for(int i=0;i<k;++i) {
        auto pick=[&](int domain,unsigned salt){
            const int lo=int(int64_t(i)*domain/k),hi=int(int64_t(i+1)*domain/k);
            return hi==lo?lo:lo+int(team::random_word(salt+37*i)%unsigned(hi-lo));
        };
        int slot=pick(m,5951),u=std::upper_bound(g.offset.begin(),g.offset.end(),slot)-g.offset.begin()-1;
        int v=g.columns[slot],a=width_estimate(g,u),b=width_estimate(g,v);
        // Test possible same-class arcs by checking every cut along the at-most-8
        // interval. Far endpoints cannot share a sampled (capped) class.
        bool same=false;
        if(std::abs(u-v)<8 && u/hybrid::tile_size==v/hybrid::tile_size) {
            same=true;
            for(int j=std::min(u,v);j<std::max(u,v) && same;++j)same=hybrid::twins(g,j);
        }
        if(!same)arc_ratio+=1./(a*b);
        int w=pick(n,3877);
        head_ratio+=w%hybrid::tile_size==0 || !hybrid::twins(g,w-1);
        int first=g.offset[u],end=g.offset[u+1],d=end-first;
        int left=std::lower_bound(g.columns.begin()+first,g.columns.begin()+end,u)-(g.columns.begin()+first);
        id_work+=double(left)*(d-left)/d;
        auto before=[&](int j){int v=g.columns[j],dv=degree(g,v);return dv<d || (dv==d && v<u);};
        if(d<=32){
            int deg=0;for(int j=first;j<end;++j)deg+=before(j);
            rank_work+=double(deg)*(d-deg)/d;
        }else{
            int cross=0;
            for(int j=0;j<8;++j) {
                int a=first+team::random_word(5673+41*i+2*j)%d;
                int b=first+team::random_word(5674+41*i+2*j)%d;
                cross+=before(a)!=before(b);
            }
            rank_work+=double(d)*cross/16;
        }
        span+=double(g.columns[end-1]-g.columns[first])/n;
        max_degree=std::max(max_degree,d);
    }
    return {arc_ratio/k,head_ratio/k,id_work/k,rank_work/k,span/k,max_degree};
}
inline double cap_traffic(double n,double m) {
    return std::max(0.,n+m-25.*1024*1024/4e6);
}
inline double dot_price(const std::vector<double>& w,const std::vector<double>& x){
    return std::inner_product(w.begin(),w.end(),x.begin(),0.);
}
struct Prices {double native,packed_cpu,packed_gpu;};
inline Prices first_prices(const Input& g,const Sample& x) {
    double n=(g.offset.size()-1)/1e6,m=g.columns.size()/1e6;
    bool id=x.id_work<=4*x.rank_work;
    double z=id?x.id_work:x.rank_work,r=x.arc_ratio;
    double b=m*r/2,q=n*x.head_ratio,s=cap_traffic(n,m),estimated_work=m*x.id_work*std::pow(r,1.5);
    double direct=dot_price(id?direct_id:direct_rank,{1,n,m,m*z,m*z*x.span,s});
    double build=dot_price(pack_price,{1,n,m,q,b,s,m*x.span});
    double inspect=dot_price(inspect_price,{1,q,b});
    double cpu=dot_price(cpu_finish,{1,q,b,estimated_work,estimated_work*x.span});
    double gpu=dot_price(gpu_forecast,{1,2*q+b,estimated_work,estimated_work*x.max_degree/128});
    return {direct,build+inspect+cpu,build+inspect+gpu};
}
// Uniform quotient-edge probes use the destination forward degree as the weight.
 // Each successful closure executes the branch that reads a class weight.
inline double closure_estimate(const Pack& p,const Census& c) {
    if(!c.visits || !p.edges)return 0;
    const int* row=p.data.get(),*dst=row+2*size_t(p.groups)+1;
    const int samples=std::min(p.edges,64);
    U64 mass=0;
    #pragma omp parallel for reduction(+:mass) schedule(static)
    for(int i=0;i<samples;++i) {
        int lo=int(int64_t(i)*p.edges/samples),hi=int(int64_t(i+1)*p.edges/samples);
        int k=lo+team::random_word(6503+31*i)%(hi-lo);
        int u=std::upper_bound(row,row+p.groups+1,k)-row-1;
        if(k+1==row[u+1])continue;
        int v=dst[k],f=row[v+1]-row[v];
        if(!f)continue;
        int w=dst[row[v]+team::random_word(1447+53*i)%f];
        if(std::binary_search(dst+k+1,dst+row[u+1],w))mass+=f;
    }
    return std::min(double(c.visits),double(mass)*p.edges/samples);
}
struct FinishPrice {double cpu,gpu;};
inline FinishPrice finish_prices(const Pack& q,const Census& c,double hits) {
    double n=q.groups/1e6,b=q.edges/1e6,M=c.visits/1e6,W=c.wedges/1e6;
    double bytes=(2*n+b+1e-6)*4;
    return {dot_price(cpu_exact,{1,n,b,M,hits/1e6,M*std::min(1.,(n+b)/0.30)}),dot_price(gpu_exact,{1,bytes,M,W,W*c.max_forward/128})};
}
inline U64 native(const Input& g,const Sample& x) {
    if(x.id_work>4*x.rank_work)return compact_direct::degree_count(g);
    if(g.columns.size()<4ULL*(g.offset.size()-1) && x.rank_work<=2)return fused_count<false>(g);
    return suffix_view::count<true>(g);
}
}
