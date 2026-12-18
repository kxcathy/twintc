#pragma once

#include "kernel.hpp"
#include "../placement/placement.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace native_checks {
struct Result {
    int classes = 0, edges = 0, max_width = 0, word_bytes = 0, width_bits = 0;
    bool inlined = false;
    unsigned long long internal = 0, residual = 0, bytes = 0;
    unsigned long long sentinel_arcs = 0, saturated_arcs = 0;
};

inline Result check_real(const Input& g, unsigned long long gold) {
    const auto native = placement::pack(g);
    const auto packed = native_width::pack(g);
    if (native.groups != packed.groups || native.edges != packed.edges)
        throw std::runtime_error("quotient dimensions changed");
    const int q = native.groups;
    const int* offsets = native.data.get();
    const int* widths = offsets + q + 1;
    const int* ids = widths + q;
    const int* encoded = packed.data.get();
    if (!std::equal(offsets, ids, encoded))
        throw std::runtime_error("offsets or native class widths changed");
    if ((packed.word_bytes != 2 && packed.word_bytes != 4) ||
        packed.width_bits < 0 || packed.width_bits >= 8 * packed.word_bytes)
        throw std::runtime_error("invalid destination layout");
    const std::uint32_t mask = (1u << packed.width_bits) - 1;
    const auto* keys = reinterpret_cast<const unsigned char*>(encoded + 2 * size_t(q) + 1);
    Result r;
    r.classes = q;
    r.edges = native.edges;
    r.width_bits = packed.width_bits;
    r.word_bytes = packed.word_bytes;
    r.inlined = packed.width_bits > 0;
    unsigned long long internal = 0;
    for (int u = 0; u < q; ++u) {
        const unsigned long long a = widths[u];
        r.max_width = std::max(r.max_width, widths[u]);
        if (a >= 3) internal += a * (a - 1) * (a - 2) / 6;
        for (int j = offsets[u]; j < offsets[u+1]; ++j) {
            std::uint32_t code;
            if (r.word_bytes == 2) {
                std::uint16_t short_code;
                std::memcpy(&short_code, keys + size_t(j) * 2, 2);
                code = short_code;
            } else {
                std::memcpy(&code, keys + size_t(j) * 4, 4);
            }
            const auto rank = code >> packed.width_bits;
            const auto tag = code & mask;
            if (rank != std::uint32_t(ids[j]))
                throw std::runtime_error("forward neighbor not in its native slot");
            const unsigned b = widths[rank];
            if (tag != std::min(b - 1, mask))
                throw std::runtime_error("destination width tag mismatch");
            r.sentinel_arcs += tag == mask;
            r.saturated_arcs += b - 1 > mask;
            internal += a * (a-1) / 2 * b + static_cast<unsigned long long>(b) * (b-1) / 2 * a;
        }
    }
    r.internal = internal;
    if (internal != native.correction || internal != packed.correction)
        throw std::runtime_error("one- or two-class triangle sum changed");
    r.residual = placement::cpu_residual(native);
    Phases inline_phase, gather_phase;
    auto cross = gpu_native_width(encoded, q, r.edges, r.width_bits, r.word_bytes, inline_phase);
    auto gathered = gpu_native_gather(encoded, q, r.edges, r.width_bits, r.word_bytes, gather_phase);
    if (cross != r.residual || gathered != cross ||
        __int128(internal) + cross != gold)
        throw std::runtime_error("CPU quotient, GPU kernels or original-graph reference disagree");
    r.bytes = inline_phase.transfer_bytes;
    const size_t expected_bytes = r.edges ? (2*size_t(q)+1)*sizeof(int) +
                                            size_t(r.edges)*r.word_bytes : 0;
    if (r.bytes != expected_bytes || r.bytes != gather_phase.transfer_bytes)
        throw std::runtime_error("matched-control payload differs");
    return r;
}

namespace detail {
using Matrix = std::vector<std::vector<bool>>;

inline Input csr(const Matrix& a, size_t extra_isolates = 0) {
    const int n = int(a.size());
    Input g{std::vector<int>(a.size() + extra_isolates + 1), {}};
    for (int u = 0; u < n; ++u) {
        for (int v = 0; v < n; ++v) if (a[u][v]) g.columns.push_back(v);
        g.offset[u+1] = int(g.columns.size());
    }
    std::fill(g.offset.begin() + n + 1, g.offset.end(), int(g.columns.size()));
    return g;
}

inline Input with_prefix(const Matrix& a, int isolates) {
    auto g = csr(a);
    g.offset.insert(g.offset.begin(), isolates, 0);
    for (int& v : g.columns) v += isolates;
    return g;
}

inline unsigned long long triples(const Matrix& a) {
    unsigned long long count = 0;
    for (size_t u = 0; u < a.size(); ++u)
        for (size_t v = u+1; v < a.size(); ++v)
            if (a[u][v])
                for (size_t w = v+1; w < a.size(); ++w) count += a[u][w] && a[v][w];
    return count;
}

inline Matrix lift(const Matrix& q, const std::vector<int>& width, std::mt19937* shuffle = nullptr) {
    std::vector<int> group;
    for (size_t i = 0; i < q.size(); ++i) group.insert(group.end(), width[i], int(i));
    if (shuffle) std::shuffle(group.begin(), group.end(), *shuffle);
    Matrix g(group.size(), std::vector<bool>(group.size()));
    for (size_t u=0; u<group.size(); ++u)
        for (size_t v=0; v<u; ++v)
            g[u][v] = g[v][u] = group[u] == group[v] || q[group[u]][group[v]];
    return g;
}

inline void join(Matrix& a, int u, int v) { a[u][v] = a[v][u] = true; }
} // namespace detail

inline void check_small() {
    using namespace detail;
    check_real(csr({}), 0);
    check_real(csr(Matrix(4,std::vector<bool>(4))), 0);
    // Two pendant edges distinguish the adjacent anchors from each other and
    // from the clique. Its two anchors are endpoints, its wide class the hit.
    Matrix seed(5,std::vector<bool>(5));
    join(seed,0,1); join(seed,0,2); join(seed,1,2);
    join(seed,0,3); join(seed,1,4);
    auto weighted = lift(seed, {2,3,31,1,1});
    const auto gold = triples(weighted);
    check_real(csr(weighted),gold);
    // Unused singleton classes grow the ID field without changing any triangle.
    auto saturated = check_real(with_prefix(weighted,10000),gold);
    if (!saturated.saturated_arcs)
        throw std::runtime_error("sparse fixture failed to exercise width overflow");
    auto wide = check_real(with_prefix(weighted,65536),gold);
    if (wide.word_bytes != 4)
        throw std::runtime_error("sparse fixture failed to exercise 32-bit destinations");

    auto no_tags = check_real(with_prefix(seed,40000),triples(seed));
    if (no_tags.word_bytes != 2 || no_tags.width_bits != 0)
        throw std::runtime_error("zero-tag 16-bit fixture was not exercised");
    auto exact_limit = lift(seed,{1,2,4,1,1});
    auto sentinel = check_real(with_prefix(exact_limit,10000),triples(exact_limit));
    if (!sentinel.sentinel_arcs || sentinel.saturated_arcs)
        throw std::runtime_error("exact-width sentinel fixture was not exercised");

    // A full-width 1024 class begins exactly at a tile boundary. Vertices 0
    // and 1 each have a private leaf; their shared 1024-clique closes a join.
    const int size = hybrid::tile_size;
    Matrix boundary(2*size,std::vector<bool>(2*size));
    join(boundary,0,1); join(boundary,0,2); join(boundary,1,3);
    for (int u = size; u < 2*size; ++u) {
        join(boundary,0,u); join(boundary,1,u);
        for (int v = size; v < u; ++v) join(boundary,u,v);
    }
    auto v = static_cast<unsigned long long>(size + 2);
    auto largest = check_real(csr(boundary), v*(v-1)*(v-2)/6);
    if (largest.max_width != size || largest.residual != static_cast<unsigned>(size))
        throw std::runtime_error("maximum-width closing operand was not reached");

    std::mt19937 rng(81137);
    for (int trial=0; trial<64; ++trial) {
        int n = 1 + int(rng()%9);
        Matrix q(n,std::vector<bool>(n));
        std::vector<int> widths(n);
        for (int u=0; u<n; ++u) {
            widths[u] = 1 + int(rng()%6);
            for (int v=0; v<u; ++v) if (rng()%2) join(q,u,v);
        }
        auto a = lift(q,widths,trial % 2 ? &rng : nullptr);
        check_real(csr(a),triples(a));
    }
    std::cout << "72 original-input oracle checks passed for both width kernels, including maximum, saturated and 32-bit representations.\n";
}
} // namespace native_checks
