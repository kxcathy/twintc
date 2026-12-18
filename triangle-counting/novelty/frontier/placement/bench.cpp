// Reuse all frozen in-house baselines and the existing graph reader.
#include "prior-driver.hpp"
#include <cuda_runtime_api.h>
#include "placement.hpp"
#include "selection.hpp"
struct Trace {
    Phases phases;
    placement::Sample sample;
    placement::Census census;
    double stage1_ms=0, stage2_ms=0,price_cpu=0,price_gpu=0,hits=0;
    bool contracted=false;
};
U64 place(const Input& g,const std::string& method,Trace& x,bool gpu_available=true){
    auto& p=x.phases;
    auto a=Clock::now();
    if(method=="placement" || method=="same_cpu" || method=="same_gpu" || method=="native"){
        if(g.offset.size()<=1025){p.route="native";return compact_direct::degree_count(g);}
        x.sample=placement::sample(g);
        auto prices=placement::first_prices(g,x.sample);
        bool build=method!="native" && omp_get_max_threads()==8 &&
            x.sample.arc_ratio<0.80 && std::min(prices.packed_cpu,prices.packed_gpu)<prices.native;
        x.stage1_ms=ms(a,Clock::now());
        if(!build){p.route="native";return placement::native(g,x.sample);}
    }
    x.contracted=true;
    a=Clock::now();auto q=placement::pack(g);
    p.build_ms=ms(a,Clock::now());p.classes=q.groups;p.forward_edges=q.edges;
    bool gpu=method=="same_gpu" || method=="placed_gpu";
    if(method=="placement" || method=="inspect" || method=="forced_placement"){
        a=Clock::now();x.census=placement::census(g,q);
        x.hits=placement::closure_estimate(q,x.census);
        auto cost=placement::finish_prices(q,x.census,x.hits);
        x.price_cpu=cost.cpu;x.price_gpu=cost.gpu;
        gpu=gpu_available && cost.gpu<cost.cpu;
        x.stage2_ms=ms(a,Clock::now());
        if(!x.census.visits){p.route="certificate";return q.correction;}
    }
    if(gpu){p.route="gpu";return q.correction+gpu_weighted(q.data.get(),q.groups,q.edges,false,p);}
    p.route="packed_cpu";a=Clock::now();U64 residual=placement::cpu_residual(q);
    p.kernel_return_ms=ms(a,Clock::now());return q.correction+residual;
}
int main(int argc,char** argv){
    omp_set_dynamic(0);
    if(argc==2){
        std::string path=argv[1];
        auto g=path.size()>=4 && path.substr(path.size()-4)==".mtx"?read_matrix(argv[1]):load(argv[1]);
        if(!std::getenv("OMP_NUM_THREADS"))omp_set_num_threads(8);
        int devices=0;bool available=cudaGetDeviceCount(&devices)==cudaSuccess && devices>0;
        Trace x;std::cout<<place(g,"placement",x,available)<<'\n';return 0;
    }
    if(argc!=7){std::cerr<<"usage: count normalized.mtx|graph.sg\nbenchmark: name graph.sg gold process rounds cal|test\n";return 2;}
    std::string graph=argv[1],kind=argv[6];auto g=load(argv[2]);U64 gold=std::stoull(argv[3]);
    int block=std::stoi(argv[4]),rounds=std::stoi(argv[5]);
    omp_set_num_threads(8);warm_cuda();
    const std::vector<std::string> previous={"selected","cpu","raw","raw_runs","original","packed_cpu","hybrid","oriented_gpu"};
    std::vector<std::string> modes;
    if(kind=="cal")modes={"native","placed_cpu","placed_gpu","inspect"};
    else {modes=previous;modes.insert(modes.end(),{"placement","same_cpu","same_gpu","forced_placement"});}
    std::mt19937 rng(15683+907*block);
    auto static_sample=placement::sample(g);
    for(int t=-1;t<rounds;++t){
        std::shuffle(modes.begin(),modes.end(),rng);
        for(const auto& method:modes){
            Trace x;auto a=Clock::now();
            U64 result=std::find(previous.begin(),previous.end(),method)==previous.end() ?
                place(g,method,x):run(g,method,x.phases);
            double elapsed=ms(a,Clock::now());
            if(result!=gold)throw std::runtime_error(graph+" "+method+": wrong count "+std::to_string(result));
            const auto& p=x.phases;const auto& c=x.census;
            if(t>=0)std::cout<<std::setprecision(12)<<graph<<','<<block<<','<<t<<','<<method<<','<<p.route<<','<<result<<','<<elapsed<<','
              <<x.stage1_ms<<','<<x.stage2_ms<<','<<p.select_ms<<','<<p.build_ms<<','<<p.upload_ms<<','<<p.kernel_return_ms<<','<<p.cleanup_ms
              <<','<<p.transfer_bytes<<','<<p.classes<<','<<p.forward_edges<<','<<c.visits<<','<<c.wedges<<','<<c.max_forward
              <<','<<x.hits<<','<<c.modal_width<<','<<c.exception_mass<<','<<int(c.used_correction)<<','<<x.price_cpu<<','<<x.price_gpu
              <<','<<g.offset.size()-1<<','<<g.columns.size()<<','<<static_sample.arc_ratio<<','<<static_sample.head_ratio
              <<','<<static_sample.id_work<<','<<static_sample.rank_work<<','<<static_sample.span<<','<<static_sample.max_degree<<'\n';
        }
    }
}
