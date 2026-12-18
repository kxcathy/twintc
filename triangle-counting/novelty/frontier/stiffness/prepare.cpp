#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
int main(int argc,char **argv){
    if(argc!=5) throw runtime_error("prepare matrix.mtx prefix expected-n expected-full-nnz");
    FILE *f=fopen(argv[1],"r");
    if(!f) throw runtime_error("input open");
    size_t cap=0; char *line=nullptr;
    auto next=[&](){if(getline(&line,&cap,f)<0)throw runtime_error("truncated matrix");};
    next();
    if(!strstr(line,"coordinate")||!strstr(line,"symmetric"))throw runtime_error("expected symmetric coordinates");
    bool pattern=strstr(line,"pattern");
    do{next();}while(line[0]=='%');
    long rows,cols,stored;
    if(sscanf(line,"%ld %ld %ld",&rows,&cols,&stored)!=3||rows!=cols||rows!=atol(argv[3]))throw runtime_error("shape");
    vector<uint64_t> edges;edges.reserve(stored);
    int64_t diag=0,zeros=0;
    for(long i=0;i<stored;i++){
        next(); char *s=line;
        long u=strtol(s,&s,10)-1,v=strtol(s,&s,10)-1;
        if(u<0||v<0||u>=rows||v>=rows)throw runtime_error("id");
        if(!pattern&&strtod(s,&s)==0){zeros++;continue;}
        if(u==v){diag++;continue;}
        if(u>v)swap(u,v);
        edges.push_back((uint64_t(u)<<32)|uint32_t(v));
    }
    free(line);fclose(f);
    const auto before=edges.size();
    sort(edges.begin(),edges.end()); edges.erase(unique(edges.begin(),edges.end()),edges.end());
    const int64_t arcs=2*edges.size(),n=rows;
    if(arcs+diag!=atol(argv[4]))throw runtime_error("nonzeros do not match SuiteSparse catalog");
    vector<int64_t> off(n+1);
    for(auto e:edges){off[1+(e>>32)]++;off[1+uint32_t(e)]++;}
    partial_sum(off.begin(),off.end(),off.begin());
    vector<int64_t> pos=off;
    vector<int32_t> col(arcs);
    for(auto e:edges){auto u=e>>32;auto v=uint32_t(e);col[pos[u]++]=v;col[pos[v]++]=u;}
    int empty=0;
    for(int u=0;u<n;++u){
        auto b=col.begin()+off[u],end=col.begin()+off[u+1];
        if(b==end)++empty;
        if(pos[u]!=off[u+1]||!is_sorted(b,end)||adjacent_find(b,end)!=end)throw runtime_error("invalid CSR row");
    }
    string prefix=argv[2];bool directed=false;
    ofstream sg(prefix+".sg",ios::binary);
    auto emit=[&](auto *x,size_t k){sg.write(reinterpret_cast<const char*>(x),k*sizeof(*x));};
    emit(&directed,1);emit(&arcs,1);emit(&n,1);emit(off.data(),off.size());emit(col.data(),col.size());sg.close();if(!sg)throw runtime_error("write SG");
    FILE *metis=fopen((prefix+".graph").c_str(),"w"); if(!metis)throw runtime_error("open METIS output");
    fprintf(metis,"%ld %zu\n",rows,edges.size());
    for(int u=0;u<n;u++){
        for(long j=off[u];j<off[u+1];j++)fprintf(metis,j==off[u]?"%d":" %d",1+col[j]);
        fputc('\n',metis);
    }
    if(fclose(metis))throw runtime_error("write METIS");
    cout<<n<<','<<stored<<','<<diag<<','<<zeros<<','<<before-edges.size()<<','<<edges.size()<<','<<empty<<'\n';
}
