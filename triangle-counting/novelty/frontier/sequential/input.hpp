#pragma once
Input load(const char* path) {
    std::ifstream file(path,std::ios::binary);
    auto read=[&](auto* a,size_t n) {
        file.read(reinterpret_cast<char*>(a),sizeof(*a)*n);
        if(!file)throw std::runtime_error("truncated .sg");
    };
    uint8_t directed;int64_t arcs,n;
    read(&directed,1);read(&arcs,1);read(&n,1);
    if(directed || arcs<0 || arcs>INT32_MAX || n<0 || n>=INT32_MAX)throw std::runtime_error("bad range");
    vector<int64_t> off(n+1);read(off.data(),off.size());
    Input g{vector<int>(off.begin(),off.end()),vector<int>(arcs)};
    read(g.columns.data(),g.columns.size());
    if(off.front()!=0 || off.back()!=arcs || !std::is_sorted(off.begin(),off.end()))
        throw std::runtime_error("bad offsets");
    return g;
}
const char* name(Route r) {
    return r==Route::quotient ? "compact" : (r==Route::degree ? "degree":"view");
}
