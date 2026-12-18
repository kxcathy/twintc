#include "frozen-placement.hpp"
#include "pack.hpp"
#include <thread>
#include <atomic>
#include "selector.hpp"
#include "../native-width/check.hpp"

unsigned long long gpu_small_alloc(const int*,int,int,int,int,Phases&);
unsigned long long gpu_small_weighted_alloc(const int*,int,int,Phases&);

namespace study {
U64 forced(const Input& g,const std::string& arm,Phases& p) {
    const auto a=Clock::now();
    if(arm=="old" || arm=="old_fast" || arm=="old_alloc"){
        auto q=placement::pack(g);
        p.build_ms=ms(a,Clock::now()); p.classes=q.groups; p.forward_edges=q.edges;
        p.route=arm=="old"?"old_gpu":arm=="old_fast"?"weighted_fast":"weighted_alloc";
        return q.correction+(arm=="old"?gpu_weighted(q.data.get(),q.groups,q.edges,false,p):
                              (arm=="old_fast"?gpu_small_weighted:gpu_small_weighted_alloc)(q.data.get(),q.groups,q.edges,p));
    }
    const bool arena=arm=="new" || arm=="new_sync" || arm=="new_alloc";
    const bool stream=arm=="new" || arm=="offset_fast";
    auto q=arena?small_transfer::pack(g):native_offset::pack(g);
    p.build_ms=ms(a,Clock::now()); p.classes=q.groups; p.forward_edges=q.edges;
    p.route=arena?"new_gpu":"offset_gpu";
    const auto kernel=arm=="new_alloc"?gpu_small_alloc:stream?gpu_small:gpu_native_offset;
    return q.correction+kernel(q.data.get(),q.groups,q.edges,q.offset_bits,q.word_bytes,p);
}

U64 route(const Input& g,const std::string& arm,Trace& trace,cost_rule::Price& price){
    auto& p=trace.phases;
    if(arm=="legacy" || arm=="placement")return place(g,arm=="legacy"?"same_gpu":"placement",trace);
    if(arm=="cpu" || arm=="raw" || arm=="raw_runs")return run(g,arm,p);
    if(arm=="policy" || arm=="old_gate" || arm=="offset_policy"){
        if(g.offset.size()<=1025){p.route="native";return compact_direct::degree_count(g);}
        const auto a=Clock::now();
        auto sample=placement::sample(g);
        const auto prior=placement::first_prices(g,sample);
        const char* selected="native";
        if(omp_get_max_threads()==8){
            if(arm=="policy"){
                const auto f=cost_rule::features(g,sample);
                price=cost_rule::predict(f,prior.native,ms(a,Clock::now()));
                selected=price.route;
            }else if(sample.arc_ratio<.8 && std::min(prior.packed_cpu,prior.packed_gpu)<prior.native){
                selected=arm=="offset_policy"?"offset_gpu":"new_gpu";
            }
        }
        p.select_ms=ms(a,Clock::now()); p.route=selected;
        if(std::string_view(selected)=="native")return placement::native(g,sample);
        if(std::string_view(selected)=="weighted_fast")return forced(g,"old_fast",p);
        if(arm=="offset_policy")return forced(g,"offset_sync",p);
        return forced(g,std::string_view(selected)=="new_gpu"?"new":"old",p);
    }
    return forced(g,arm,p);
}

void check(const Input& g,U64 gold){
    auto q=small_transfer::pack(g);
    auto w=placement::pack(g);
    if(q.groups!=w.groups || q.edges!=w.edges || q.correction!=w.correction)
        throw std::runtime_error("native partition differs");
    auto h=q.data.get(), src=w.data.get();
    const unsigned mask=q.offset_bits<0?~0u:((1u<<q.offset_bits)-1);
    const size_t words=q.groups+1+(q.offset_bits<0?q.groups:0);
    const auto keys=reinterpret_cast<const unsigned char*>(h+words);
    for(int i=0;i<q.groups;++i){
        unsigned v=unsigned(h[i]);
        int width=q.offset_bits<0?h[q.groups+1+i]:int((v>>q.offset_bits)+1);
        if((v&mask)!=unsigned(src[i]) || width!=src[w.groups+1+i])throw std::runtime_error("wrong row descriptor");
    }
    if(h[q.groups]!=q.edges)throw std::runtime_error("wrong sentinel");
    for(int i=0;i<q.edges;++i){
        uint32_t key=0;
        std::memcpy(&key,keys+size_t(i)*q.word_bytes,q.word_bytes);
        if(key!=unsigned(src[2*w.groups+1+i]))throw std::runtime_error("rank or order changed");
    }
    Phases p,b;
    auto residual=placement::cpu_residual(w);
    if(residual+q.correction!=gold || gpu_small(h,q.groups,q.edges,q.offset_bits,q.word_bytes,p)!=residual ||
       gpu_small_weighted(src,w.groups,w.edges,b)!=residual ||
       p.transfer_bytes!=(q.edges?4*words+size_t(q.word_bytes)*q.edges:0))
        throw std::runtime_error("GPU count, transfer or gold mismatch");
}

void fixtures(){
    using namespace native_checks::detail;
    check(csr({}),0); check(csr(Matrix(7,std::vector<bool>(7))),0);
    Matrix s(5,std::vector<bool>(5));
    join(s,0,1);join(s,0,2);join(s,1,2);join(s,0,3);join(s,1,4);
    for(int pre:{65531,65532})check(with_prefix(s,pre),triples(s));
    auto big=lift(s,{2,3,31,1,1});check(csr(big),triples(big));
    // Exercise explicit-width rows under simultaneous calls with distinct
    // answers. Any caller that misses the device-slot lease must stay exact.
    auto small=native_offset::pack(csr(big),true);
    auto wide=native_offset::pack(with_prefix(s,65537),true);
    const U64 gold1=triples(big),gold2=triples(s);
    std::atomic<bool> ok{true};
    auto worker=[&](const native_offset::Pack& q,U64 gold){
        for(int i=0;i<24;++i){
            Phases phases;
            if(gpu_small(q.data.get(),q.groups,q.edges,q.offset_bits,q.word_bytes,phases)+q.correction!=gold)
                ok=false;
        }
    };
    std::thread other(worker,std::cref(small),gold1);
    worker(wide,gold2);other.join();
    if(!ok)throw std::runtime_error("concurrent explicit-width count failed");
    std::mt19937 rng(39917);
    for(int j=0;j<48;++j){
        int n=2+rng()%8; Matrix m(n,std::vector<bool>(n)); std::vector<int> w(n);
        for(int u=0;u<n;++u){w[u]=1+rng()%6;for(int v=0;v<u;++v)if(rng()%2)join(m,u,v);}
        auto a=lift(m,w,j%2?&rng:nullptr);check(csr(a),triples(a));
    }
}

void copy(int block){
    std::vector<int> host((1<<24)/4,13);
    std::vector<size_t> sizes;
    for(int exp=12;exp<=24;++exp)sizes.push_back(size_t(1)<<exp);
    sizes.push_back(small_limit::capacity-8);
    sizes.push_back(small_limit::capacity-7);
    std::mt19937 rng(931+571*block);
    std::shuffle(sizes.begin(),sizes.end(),rng);
    // Per-size warmup precedes paired randomized protocol order.
    for(size_t bytes:sizes){
        for(int rep=-3;rep<15;++rep){
            const bool first=rng()%2;
            for(bool stream:{first,!first}){
                double t=small_copy_trial(host.data(),bytes,stream);
                if(rep>=0)std::cout<<block<<','<<rep<<','<<stream<<','<<bytes<<','<<t<<'\n';
            }
        }
    }
}
}

int main(int argc,char** argv){
    omp_set_dynamic(0);
    if(!std::getenv("OMP_NUM_THREADS"))omp_set_num_threads(8);
    std::cout<<std::setprecision(12);
    if(argc==2 && std::string(argv[1])=="fixtures"){warm_cuda();study::fixtures();std::cout<<"53 original-input fixtures and 48 concurrent explicit-width calls passed\n";return 0;}
    if(argc==3 && std::string(argv[1])=="copy"){warm_cuda();study::copy(std::stoi(argv[2]));return 0;}
    if(argc==3 && std::string(argv[1])=="count"){
        std::string path=argv[2];auto g=path.size()>=4 && path.substr(path.size()-4)==".mtx"?read_matrix(argv[2]):load(argv[2]);
        int devices=0;
        if(cudaGetDeviceCount(&devices)!=cudaSuccess || !devices){
            Trace t;std::cout<<place(g,"native",t,false)<<'\n';return 0;
        }
        Trace t;cost_rule::Price p{};std::cout<<study::route(g,"policy",t,p)<<'\n';return 0;
    }
    if(argc!=7){std::cerr<<"count graph.sg|graph.mtx, fixtures, copy block, or name file.sg gold block rounds cal|test|check\n";return 2;}
    const std::string graph=argv[1],kind=argv[6];auto g=load(argv[2]);
    const U64 gold=std::stoull(argv[3]);const int block=std::stoi(argv[4]),rounds=std::stoi(argv[5]);
    if(kind.rfind("cold_",0)==0){
        auto arm=kind.substr(5);Phases phases;
        auto a=Clock::now();auto value=study::forced(g,arm,phases);double t=ms(a,Clock::now());
        if(value!=gold)throw std::runtime_error("cold answer mismatch");
        std::cout<<graph<<','<<block<<','<<arm<<','<<value<<','<<t<<'\n';return 0;
    }
    warm_cuda();
    if(kind=="check"){study::check(g,gold);std::cout<<graph<<','<<gold<<",pass\n";return 0;}
    std::mt19937 rng(17501+1013*block);
    auto s=placement::sample(g);auto f=cost_rule::features(g,s);auto prior=placement::first_prices(g,s);
    std::vector<std::string> arms;
    if(kind=="cal")arms={"old","new","native","copy_old","copy_new","copy_fast"};
    else if(kind=="test")arms={"old","new","old_fast","offset_fast","old_alloc","new_alloc","new_sync","offset_sync","policy","old_gate","offset_policy","legacy","placement","cpu","raw","raw_runs"};
    else return 2;
    for(int rep=-1;rep<rounds;++rep){
        std::shuffle(arms.begin(),arms.end(),rng);
        for(const auto& arm:arms){
            Trace tr;cost_rule::Price price{};
            auto a=Clock::now();
            const bool copy_only=arm=="copy_old" || arm=="copy_new" || arm=="copy_fast";
            U64 result=0;
            if(copy_only){
                const bool stream=arm!="copy_old";
                auto probe=[&](const int* data,size_t bytes){
                    tr.phases.build_ms=ms(a,Clock::now());tr.phases.transfer_bytes=bytes;
                    if(bytes)tr.phases.kernel_return_ms=small_copy_trial(data,bytes,stream);
                };
                if(arm=="copy_new"){
                    auto q=small_transfer::pack(g);
                    size_t words=size_t(q.groups)+1+(q.offset_bits<0?q.groups:0);
                    probe(q.data.get(),q.edges?4*words+size_t(q.word_bytes)*q.edges:0);
                }else{
                    auto q=placement::pack(g);
                    probe(q.data.get(),q.edges?4*(2*size_t(q.groups)+1+q.edges):0);
                }
            } else result=arm=="native"?placement::native(g,s):study::route(g,arm,tr,price);
            double full=ms(a,Clock::now());
            const auto& p=tr.phases;
            if(!copy_only && result!=gold)throw std::runtime_error(graph+" wrong count in "+arm);
            if(rep<0)continue;
            std::cout<<graph<<','<<block<<','<<rep<<','<<arm<<','<<p.route<<','<<(copy_only?std::string{}:std::to_string(result))<<','<<full<<','<<p.build_ms<<','
              <<p.select_ms+tr.stage1_ms+tr.stage2_ms<<','<<p.upload_ms<<','<<p.kernel_return_ms<<','<<p.cleanup_ms<<','
              <<p.transfer_bytes<<','<<p.classes<<','<<p.forward_edges;
            for(double v:f.build)std::cout<<','<<v;
            std::cout<<','<<f.compute[2]<<','<<prior.native<<','<<price.old_build<<','<<price.new_build<<','<<price.old_transfer<<','
              <<price.new_transfer<<','<<price.old_gpu<<','<<price.new_gpu<<','<<price.cpu<<','<<f.old_bytes<<','<<f.new_bytes<<','<<price.matched_transfer<<','<<price.matched_gpu<<'\n';
        }
    }
}
