#pragma once
namespace compact_direct {
// Retain input-row capacity for a degree orientation. Only initialized forward slots are read.
inline U64 degree_count(const Input& g) {
    const int n=int(g.offset.size())-1;
    std::unique_ptr<int[]> ends(new int[n]);
    std::unique_ptr<int[]> dst(new int[g.columns.size()]);
    U64 triangles=0;
    #pragma omp parallel reduction(+:triangles)
    {
        std::vector<unsigned char> marked(n);
        #pragma omp for schedule(static)
        for(int u=0;u<n;++u) {
            int begin=g.offset[u],end=g.offset[u+1],du=end-begin,out=begin;
            for(int i=begin;i<end;++i) {
                int v=g.columns[i],dv=g.offset[v+1]-g.offset[v];
                dst[out]=v;
                out+=dv>du || (dv==du && v>u);
            }
            ends[u]=out;
        }
        #pragma omp for schedule(dynamic,64)
        for(int u=0;u<n;++u) {
            int start=g.offset[u],end=ends[u];
            if(end-start<2)continue;
            for(int i=start;i<end;++i)marked[dst[i]]=1;
            U64 count=0;
            for(int i=start;i<end;++i) {
                int v=dst[i];
                for(int j=g.offset[v];j<ends[v];++j)count+=marked[dst[j]];
            }
            triangles+=count;
            for(int i=start;i<end;++i)marked[dst[i]]=0;
        }
    }
    return triangles;
}

// The least (degree,ID) endpoint owns a triangle. A worker keeps only the current forward row;
// checking adjacency of the other two endpoints needs no shared orientation or marker reset.
inline U64 wedges(const Input& g) {
    const int n=int(g.offset.size())-1; U64 triangles=0;
    #pragma omp parallel reduction(+:triangles)
    {
        std::vector<int> neighbors;
        #pragma omp for schedule(dynamic,128)
        for(int u=0;u<n;++u) {
            int lo=g.offset[u],hi=g.offset[u+1],d=hi-lo;
            if(d<2)continue;
            neighbors.clear();
            for(int i=lo;i<hi;++i) {
                int v=g.columns[i],dv=g.offset[v+1]-g.offset[v];
                if(dv>d || (dv==d && v>u))neighbors.push_back(v);
            }
            for(size_t a=0;a+1<neighbors.size();++a) {
                int v=neighbors[a],start=g.offset[v],end=g.offset[v+1];
                for(size_t b=a+1;b<neighbors.size();++b) {
                    int w=neighbors[b],begin=g.offset[w],last=g.offset[w+1];
                    if(end-start<=last-begin)
                        triangles+=std::binary_search(g.columns.begin()+start,g.columns.begin()+end,w);
                    else
                        triangles+=std::binary_search(g.columns.begin()+begin,g.columns.begin()+last,v);
                }
            }
        }
    }
    return triangles;
}
}
