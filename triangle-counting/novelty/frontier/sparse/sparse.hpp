#pragma once

// Verify one non-tree edge of a forward wedge. Only sorted, immutable rows are read.
static inline bool closes(const Input& g, int v, int w) {
    int begin=g.offset[v], end=g.offset[v+1];
    int other=g.offset[w], other_end=g.offset[w+1];
    if (other_end-other < end-begin) {
        begin=other; end=other_end; w=v;
    }
    if (end-begin>12)
        return std::binary_search(g.columns.begin()+begin,g.columns.begin()+end,w);
    for (int k=begin; k<end; ++k)
        if (g.columns[k]==w) return true;
    return false;
}

static inline U64 intersect_tail(const Input& g, int i, int end) {
    const int v=g.columns[i], begin=g.offset[v], last=g.offset[v+1];
    const int* a=g.columns.data()+i+1;
    const int* ae=g.columns.data()+end;
    const int* b=g.columns.data()+begin;
    const int* be=g.columns.data()+last;
    U64 count=0;
    if (b==be || *a>be[-1] || *b>ae[-1]) return 0;
    if (be-b>4*(ae-a)) {
        for (;a<ae;++a) {
            b=std::lower_bound(b,be,*a);
            if (b==be) break;
            if (*b==*a) {++count; ++b;}
        }
    } else if (ae-a>4*(be-b)) {
        for (;b<be;++b) {
            a=std::lower_bound(a,ae,*b);
            if (a==ae) break;
            if (*a==*b) {++count; ++a;}
        }
    } else {
        while (a<ae && b<be) {
            if (*a<*b) ++a;
            else if (*a>*b) ++b;
            else {++a; ++b; ++count;}
        }
    }
    return count;
}

template<bool pairs>
U64 fused_count(const Input& g) {
    const int n=g.offset.size()-1;
    U64 total=0;
    #pragma omp parallel for schedule(static) reduction(+:total)
    for (int u=0; u<n; ++u) {
        int begin=g.offset[u], end=g.offset[u+1];
        if (end-begin<2 || g.columns[end-2]<=u) continue;
        int first=end-2;
        while (first>begin && g.columns[first-1]>u) --first;
        for (int i=first; i<end-1; ++i) {
            if (pairs && end-i<=8) {
                for (int j=i+1; j<end; ++j)
                    total+=closes(g,g.columns[i],g.columns[j]);
            } else {
                total+=intersect_tail(g,i,end);
            }
        }
    }
    return total;
}

template<bool pairs>
U64 sparse_policy(const Input& g) {
    if (g.offset.size()<=1025) return direct_count<false>(direct_forward(g));
    const Estimate x=estimate(g);
    if (g.columns.size()<4ULL*(g.offset.size()-1) && x.deg_work<=2)
        return fused_count<pairs>(g);
    Route route=decide(x);
    if (route==Route::quotient) {
        auto c=scan_repair(g);
        return compact_owner<false>(g,c);
    }
    if (route==Route::view) return view_count(g);
    return direct_count<false>(direct_forward(g));
}
