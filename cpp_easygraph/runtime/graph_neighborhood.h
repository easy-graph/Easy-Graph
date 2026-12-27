#pragma once

// A selected structural-hole score depends on ties inside its closed
// one-hop neighborhood and on the *full* strength and maximum of each
// neighbor. Keep those two numbers even for ties crossing the boundary.
#include <algorithm>
#include <bitset>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>


#if defined(__x86_64__) && !defined(_MSC_VER) && \
    ((defined(__clang__) && __clang_major__ >= 10) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 9))
#include <immintrin.h>
#define EG_SLICE_VECTOR
#endif

namespace eg_neighborhood {
namespace py = pybind11;
using Id = std::int32_t;
using Byte = std::uint8_t;
using Size = std::int64_t;

// Renumber retained vertices in ascending order. The prefix table stores
// one entry per 64 vertices, so a lookup needs one word and a popcount.
struct Members {
    std::vector<std::uint64_t> words;
    std::vector<Id> before;

    explicit Members(Size n) : words((n + 63) / 64, 0) {}
    static std::uint64_t bit(Id i) { return std::uint64_t(1) << (i & 63); }
    void mark(Id i) { words[i >> 6] |= bit(i); }
    bool has(Id i) const { return (words[i >> 6] & bit(i)) != 0; }
    Id index(Id i) const {
        return before[i >> 6] + static_cast<Id>(
            std::bitset<64>(words[i >> 6] & (bit(i) - 1)).count());
    }
    Id build() {
        before.resize(words.size());
        Id n = 0;
        for (std::size_t i = 0; i < words.size(); ++i) {
            before[i] = n;
            n += static_cast<Id>(std::bitset<64>(words[i]).count());
        }
        return n;
    }
};

// For a hub with millions of successors but few predecessors, probing
// every destination row dominates the scan. Keep a bounded list of
// incoming edge positions for such hubs. An overflow still permits the
// exact outgoing-row lookup. Each worker owns at most 4 MiB of positions.
struct Incoming {
    std::vector<Size> sum;
    std::vector<Byte> peak;
    std::vector<Id> count;
    std::vector<Id> positions;
    const Id* offsets;

    Incoming(Id k, bool weighted, const std::vector<Id>& space)
        : sum(k, 0), peak(weighted ? k : 0, 0), count(space.back() ? k : 0, 0),
          positions(space.back()), offsets(space.data()) {}

    void add(Id i, Id j, const Byte* w) {
        sum[i] += w ? w[j] : 1;
        if (w) peak[i] = std::max(peak[i], w[j]);
        if (positions.empty()) return;
        const auto width = offsets[i + 1] - offsets[i];
        if (width && count[i] < width) positions[offsets[i] + count[i]++] = j;
        else if (width) count[i] = width + 1;
    }

    bool probe(Id i, Id u, Size n, const Id* row, const Id* col,
               const Byte* w, int& maximum) const {
        if (!sum[i]) return true;
        if (positions.empty()) return false;
        const auto width = offsets[i + 1] - offsets[i];
        if (!width) return false;
        const auto* first = col + row[u];
        const auto* end = col + row[u + 1];
        for (Id l = 0; l < std::min(count[i], width); ++l) {
            if (maximum == (w ? 510 : 2)) return true;
            const Id pos = positions[offsets[i] + l];
            const auto v = static_cast<Id>(std::upper_bound(row, row + n + 1, pos) - row - 1);
            const auto* found = std::lower_bound(first, end, v);
            if (found != end && *found == v)
                maximum = std::max(maximum, w ? int(w[pos]) + w[found - col] : 2);
        }
        return count[i] <= width;
    }
};

inline std::vector<Id> probe_space(const std::vector<Id>& vertices, const Id* r) {
    std::vector<Id> space(vertices.size() + 1);
    Size requested = 0;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const Id u = vertices[i], degree = r[u + 1] - r[u];
        const Id cap = degree < 512 ? 0 : std::min<Id>(4096, degree / 16);
        requested += cap;
        space[i + 1] = cap;
    }
    const Id scale = std::max<Id>(1, static_cast<Id>((requested + (1 << 20) - 1) >> 20));
    for (std::size_t i = 1; i < space.size(); ++i)
        space[i] = space[i - 1] + space[i] / scale;
    return space;
}

// Reject most unrelated destinations with a small table that stays in
// L1. A match is only a candidate. The exact set decides membership.
struct Filter {
    static constexpr unsigned mask = (1u << 12) - 1;
    std::uint32_t words[mask + 1] = {};
    void mark(Id i) {
        words[(i >> 5) & mask] |= std::uint32_t(1) << (i & 31);
    }
};

#ifdef EG_SLICE_VECTOR
__attribute__((target("avx512f")))
inline unsigned candidates(const Filter& f, __m512i v) {
    const auto bit = _mm512_and_si512(v, _mm512_set1_epi32(31));
    const auto key = _mm512_and_si512(_mm512_srli_epi32(v, 5),
                                      _mm512_set1_epi32(Filter::mask));
    const auto flags = _mm512_i32gather_epi32(key, f.words, 4);
    return _mm512_test_epi32_mask(flags, _mm512_sllv_epi32(_mm512_set1_epi32(1), bit));
}

__attribute__((target("avx512f")))
inline bool scan_row(const Filter& f, const Members& selected,
                     const Id* c, Id n, Id u, Size j, Size stop,
                     int& invalid, int& unsupported) {
    const __m512i upper = _mm512_set1_epi32(n);
    const __m512i self = _mm512_set1_epi32(u);
    __m512i prev = _mm512_set1_epi32(-1);
    bool hit = false;
    for (; j < stop; j += 16) {
        const unsigned active = stop - j >= 16 ? 0xffffu : (1u << (stop - j)) - 1;
        const auto v = _mm512_maskz_loadu_epi32(active, c + j);
        const auto before = _mm512_alignr_epi32(v, prev, 15);
        const unsigned out = _mm512_cmpge_epu32_mask(v, upper);
        invalid |= (out | _mm512_cmple_epi32_mask(v, before)) & active;
        unsupported |= _mm512_cmpeq_epi32_mask(v, self) & active;
        if (!hit) {
            unsigned mask = candidates(f, v) & active & ~out;
            while (mask && !hit) {
                hit = selected.has(c[j + __builtin_ctz(mask)]);
                mask &= mask - 1;
            }
        }
        prev = v;
    }
    return hit;
}

template<bool folded>
__attribute__((target("avx512f")))
inline void count_incoming(const Filter& f, const Members& live, const Id* c,
                           const Byte* w, Size begin, Size end,
                           Incoming& incoming) {
    for (Size j = begin; j < end; j += 16) {
        const unsigned active = end - j >= 16 ? 0xffffu : (1u << (end - j)) - 1;
        const auto v = _mm512_maskz_loadu_epi32(active, c + j);
        unsigned mask;
        if (folded) {
            mask = candidates(f, v) & active;
        } else {
            const auto flags = _mm512_i32gather_epi32(_mm512_srli_epi32(v, 5), live.words.data(), 4);
            const auto bit = _mm512_and_si512(v, _mm512_set1_epi32(31));
            mask = _mm512_test_epi32_mask(flags, _mm512_sllv_epi32(_mm512_set1_epi32(1), bit)) & active;
        }
        while (mask) {
            const auto pos = j + __builtin_ctz(mask);
            mask &= mask - 1;
            const Id id = c[pos];
            if (folded && !live.has(id)) continue;
            const Id i = live.index(id);
            incoming.add(i, static_cast<Id>(pos), w);
        }
    }
}
#endif

template<class T>
inline bool column(const py::array& a) {
    return a.ndim() == 1 && (a.flags() & py::array::c_style) &&
           py::array_t<T>::check_(a) &&
           reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) == 0;
}

// The caller supplies canonical outgoing rows. For an undirected graph
// CSRGraph has already checked the presence and cost of every reverse edge.
inline py::object select(const py::array& row, const py::array& col,
                         const py::object& weights, const py::array& ids,
                         bool directed, Id limit, int workers, bool checked) {
    const Size n = row.size() - 1, m = col.size();
    if (n < 0 || n > std::numeric_limits<Id>::max() ||
        m > std::numeric_limits<Id>::max() || !column<Id>(row) ||
        !column<Id>(col) || !column<Size>(ids) || limit < 0)
        throw py::value_error("Expected contiguous int32 CSR and int64 node positions");
    if (ids.size() == 0 || ids.size() > 4096) return py::none();
    const auto* r = static_cast<const Id*>(row.data());
    const auto* c = static_cast<const Id*>(col.data());
    const auto* query = static_cast<const Size*>(ids.data());
    const Byte* w = nullptr;
    if (!weights.is_none()) {
        if (!py::isinstance<py::array>(weights))
            throw py::value_error("Expected a byte weight column");
        const auto data = py::reinterpret_borrow<py::array>(weights);
        if (!column<Byte>(data) || data.size() != m)
            throw py::value_error("Expected one byte weight per edge");
        w = static_cast<const Byte*>(data.data());
    }
    if (r[0] || r[n] != m)
        throw py::value_error("Invalid neighborhood row boundaries");
    const Id cap = std::min<Id>(limit, 1 << 19);
    bool over = false;
    for (Size i = 0; i < ids.size(); ++i) {
        const auto u = query[i];
        if (u < 0 || u >= n) throw py::value_error("Node position outside the graph");
        // A canonical row needs room for its neighbors and the center.
        // A self-loop already makes the slice unsupported.
        if (checked && r[u + 1] - r[u] >= cap) over = true;
    }
    if (over) return py::none();
    Members selected(n);
#ifdef EG_SLICE_VECTOR
    Filter filter;
#endif
    for (Size i = 0; i < ids.size(); ++i) {
        selected.mark(static_cast<Id>(query[i]));
#ifdef EG_SLICE_VECTOR
        filter.mark(static_cast<Id>(query[i]));
#endif
    }
    Members live = selected;
    const Size queries = ids.size();
    int invalid = 0, unsupported = 0;
    Id k = 0;
#ifdef EG_SLICE_VECTOR
    const bool vector = directed && n >= (1 << 15) && __builtin_cpu_supports("avx512f");
#endif
    {
        py::gil_scoped_release release;
        // Distinct blocks own non-overlapping 64-bit words. The selected
        // set stays fixed, so a two-hop vertex cannot enter the frontier.
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1) reduction(|:invalid,unsupported)
#endif
        for (Size first = 0; first < n; first += 256) {
            for (Size u = first; u < std::min(first + 256, n); ++u) {
                if (r[u] < 0 || r[u + 1] < r[u] || r[u + 1] > m) {
                    invalid = 1;
                    continue;
                }
#ifdef EG_SLICE_VECTOR
                if (vector && r[u + 1] - r[u] >= 16) {
                    if (scan_row(filter, selected, c, n, static_cast<Id>(u),
                                 r[u], r[u + 1], invalid, unsupported))
                        live.mark(static_cast<Id>(u));
                    if (w && std::find(w + r[u], w + r[u + 1], Byte(0)) != w + r[u + 1])
                        unsupported = 1;
                    continue;
                }
#endif
                Id previous = -1;
                bool predecessor = false;
                for (Id j = r[u]; j < r[u + 1]; ++j) {
                    const Id v = c[j];
                    if (v <= previous || v >= n) {
                        invalid = 1;
                        continue;
                    }
                    previous = v;
                    predecessor |= directed && selected.has(v);
                    unsupported |= (v == u) || (w && !w[j]);
                }
                if (predecessor) live.mark(static_cast<Id>(u));
            }
        }
        if (invalid) throw std::invalid_argument("Invalid or unsorted CSR for neighborhood");
        if (!unsupported) {
            for (Size i = 0; i < queries; ++i) {
                const auto u = query[i];
                for (Id j = r[u]; j < r[u + 1]; ++j) live.mark(c[j]);
            }
            k = live.build();
        }
    }
    if (unsupported || k > cap) return py::none();
    std::vector<Id> vertices;
    vertices.reserve(k);
    py::array_t<Id> offsets(k + 1);
    py::array_t<Size> mapped(queries);
    auto* ptr = offsets.mutable_data();
    for (Size i = 0; i < queries; ++i)
        mapped.mutable_data()[i] = live.index(static_cast<Id>(query[i]));
    ptr[0] = 0;
    {
        py::gil_scoped_release release;
        for (Size i = 0; i < n; ++i)
            if (live.has(static_cast<Id>(i))) vertices.push_back(static_cast<Id>(i));
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 512) if(workers > 1)
#endif
        for (Id i = 0; i < k; ++i) {
            Id u = vertices[i], count = 0;
            for (Id j = r[u]; j < r[u + 1]; ++j) count += live.has(c[j]);
            ptr[i + 1] = count;
        }
        for (Id i = 0; i < k; ++i) ptr[i + 1] += ptr[i];
    }
    if (ptr[k] > (1 << 22)) return py::none();
    py::array_t<Id> columns(ptr[k]);
    py::array_t<Byte> costs(w ? ptr[k] : 0);
    py::array_t<double> strength(k), peak(k);
    auto* edge = columns.mutable_data();
    auto* value = costs.mutable_data();
    auto* sums = strength.mutable_data();
    auto* maxima = peak.mutable_data();
    {
        py::gil_scoped_release release;
        // Incoming-only ties affect both denominators. Use per-worker
        // counters instead of constructing the full transposed graph.
        std::vector<Id> space;
        std::vector<Incoming> incoming;
        if (directed) {
            space = probe_space(vertices, r);
            incoming.reserve(workers);
            for (int p = 0; p < workers; ++p) incoming.emplace_back(k, w != nullptr, space);
#ifdef EG_SLICE_VECTOR
            Filter retained;
            const bool fold = k <= 4096 && n > (1 << 21);
            if (vector && fold)
                for (Id v : vertices) retained.mark(v);
#endif
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1)
#endif
            for (int p = 0; p < workers; ++p) {
#ifdef EG_SLICE_VECTOR
                if (vector) {
                    auto fn = fold ? count_incoming<true> : count_incoming<false>;
                    fn(retained, live, c, w, m * p / workers,
                       m * (p + 1) / workers, incoming[p]);
                    continue;
                }
#endif
                for (Size j = m * p / workers; j < m * (p + 1) / workers; ++j) {
                    const Id v = c[j];
                    if (!live.has(v)) continue;
                    incoming[p].add(live.index(v), static_cast<Id>(j), w);
                }
            }
        }
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 128) if(workers > 1)
#endif
        for (Id i = 0; i < k; ++i) {
            const Id u = vertices[i];
            Size total = 0;
            int maximum = 0;
            int incoming_peak = 0;
            bool complete = true;
            for (const auto& part : incoming) {
                total += part.sum[i];
                if (w) incoming_peak = std::max(incoming_peak, int(part.peak[i]));
                complete &= part.probe(i, u, n, r, c, w, maximum);
            }
            if (!w && total) incoming_peak = 1;
            maximum = std::max(maximum, incoming_peak);
            const bool has_incoming = total > 0 && !complete;
            Id next = ptr[i];
            for (Id j = r[u]; j < r[u + 1]; ++j) {
                const Id v = c[j];
                int cost = w ? w[j] : 1;
                total += cost;
                if (live.has(v)) {
                    edge[next] = live.index(v);
                    if (w) value[next] = w[j];
                    ++next;
                }
                // A reciprocal pair can have its other endpoint outside
                // the slice. That pair still sets the maximum of this row.
                if (has_incoming && maximum < cost + incoming_peak) {
                    const Id* end = c + r[v + 1];
                    const Id* found = std::lower_bound(c + r[v], end, u);
                    if (found != end && *found == u) cost += w ? w[found - c] : 1;
                }
                maximum = std::max(maximum, cost);
            }
            sums[i] = static_cast<double>(total);
            maxima[i] = maximum;
        }
    }
    return py::make_tuple(offsets, columns, costs, strength, peak, mapped);
}
}  // namespace eg_neighborhood
#ifdef EG_SLICE_VECTOR
#undef EG_SLICE_VECTOR
#endif
