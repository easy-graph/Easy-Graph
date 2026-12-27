#pragma once

// Group integer endpoints into canonical rows without constructing adjacency
// dictionaries. The low 32 bits of a key preserve the input position, including
// for reverse arcs introduced while building an undirected graph.
#include "graph_symmetry.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>
#include <pybind11/numpy.h>

namespace easygraph_coo {
namespace py = pybind11;
using Id = std::int32_t;
using Key = std::uint64_t;
constexpr char duplicate_edge[] = "Duplicate COO edge. Pass duplicates='last' to keep the last value";

// Hand off a private endpoint column without publishing a writable alias.
// The CSR validator binds it to the exact offsets it checked. Unrelated
// read-only arrays (including file views) have no such guarantee.
constexpr char column_owner[] = "easygraph.csr.columns";
struct PrivateColumn {
    py::array storage;
    py::object offsets;
};

inline py::array_t<Id> seal(const py::array& storage, py::object offsets = {}) {
    std::unique_ptr<PrivateColumn> data(new PrivateColumn{storage, std::move(offsets)});
    py::capsule owner(data.get(), column_owner, [](void* p) {
        delete static_cast<PrivateColumn*>(p);
    });
    data.release();
    py::array_t<Id> out({storage.size()}, {sizeof(Id)}, static_cast<const Id*>(storage.data()), owner);
    out.attr("setflags")(false);
    return out;
}

inline const PrivateColumn* sealed(const py::array& col) {
    const auto base = col.base();
    if (col.writeable() || !PyCapsule_IsValid(base.ptr(), column_owner)) return nullptr;
    auto* data = static_cast<PrivateColumn*>(PyCapsule_GetPointer(base.ptr(), column_owner));
    return data->storage.data() == col.data() && data->storage.size() == col.size() ? data : nullptr;
}

// The final column array doubles as an index buffer. Split it into
// disjoint runs of up to 256 source rows. Histogramming one run at a
// time bounds random accesses and avoids a sort of the full edge list.
struct Span {
    Id cursor = 0, end = 0;
};

struct Partition {
    static constexpr Id width = 256;
    const Id *a, *b;
    Id n, m;
    bool directed, last;
    int workers;

    Id runs() const { return n ? 1 + (n - 1) / width : 0; }

    Id begin(Id tile) const {
        return static_cast<Id>(std::min<std::int64_t>(n, std::int64_t(tile) * width));
    }

    // Count first, then assign each worker its own interval per run.
    // Validate writes again in case a caller changes an array between passes.
    template<bool write>
    void scatter(std::vector<Span>& spans, Id* col) const {
        unsigned invalid = 0;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1) reduction(|:invalid)
#endif
        for (int t = 0; t < workers; ++t) {
            auto* block = spans.data() + std::size_t(t) * runs();
            const auto left = std::int64_t(m) * t / workers;
            const auto right = std::int64_t(m) * (t + 1) / workers;
            unsigned bad = 0;
            auto emit = [&](Id u, Id id) {
                auto& slot = block[u / width];
                if (!write) ++slot.end;
                else if (slot.cursor < slot.end) col[slot.cursor++] = id;
                else bad = 1;
            };
            for (Id i = static_cast<Id>(left); i < right; ++i) {
                const Id u = a[i], v = b[i];
                if (u < 0 || u >= n || v < 0 || v >= n) {
                    bad = 1;
                    continue;
                }
                // A shuffled prefix may have ended the grouped scan. Include
                // pairs straddling worker boundaries in this count pass.
                if (!write && !last && i &&
                    ((u == a[i-1] && v == b[i-1]) ||
                     (!directed && u == b[i-1] && v == a[i-1]))) {
                    bad |= 2;
                    break;
                }
                emit(u, i);
                if (!directed && u != v) emit(v, ~i);
            }
            if (write)
                for (Id j = 0; j < runs(); ++j) bad |= block[j].cursor != block[j].end;
            invalid |= bad;
        }
        if (invalid & 1) throw py::value_error("Invalid or changing COO endpoints");
        if (invalid & 2) throw py::value_error(duplicate_edge);
    }

    void intervals(std::vector<Span>& spans, Id* ptr) const {
        scatter<false>(spans, nullptr);
        Id offset = 0;
        ptr[0] = 0;
        for (Id tile = 0; tile < runs(); ++tile) {
            for (int t = 0; t < workers; ++t) {
                auto& slot = spans[std::size_t(t) * runs() + tile];
                slot.cursor = offset;
                offset += slot.end;
                slot.end = offset;
            }
            ptr[begin(tile + 1)] = offset;
        }
    }

    // No allocation, locks or Python calls in the row-sorting workers.
    bool fill(Id tile, Id* ptr, const Id* col, Key* keys) const {
        const Id first = begin(tile), stop = begin(tile + 1);
        const Id lo = ptr[first], hi = ptr[stop];
        Id cursor[width] = {};
        for (Id j = lo; j < hi; ++j) {
            const auto i = col[j];
            const Id u = i < 0 ? b[~i] : a[i];
            if (u < first || u >= stop) return false;
            ++cursor[u - first];
        }
        Id offset = lo;
        for (Id u = first; u < stop; ++u) {
            auto& pos = cursor[u - first];
            const auto len = pos;
            pos = offset;
            offset += len;
            if (u + 1 < stop) ptr[u + 1] = offset;
        }
        for (Id j = lo; j < hi; ++j) {
            const auto token = col[j];
            const auto index = token < 0 ? ~token : token;
            const Id u = token < 0 ? b[index] : a[index];
            const Id v = token < 0 ? a[index] : b[index];
            if (u < first || u >= stop || v < 0 || v >= n ||
                cursor[u - first] >= ptr[u + 1]) return false;
            keys[cursor[u - first]++ - lo] = (Key(v) << 32) | index;
        }
        return true;
    }
};

// For a sorted upper or lower triangle, every vertex sees its smaller
// neighbors before its larger ones. This includes diagonal entries, which
// appear once. No column sort or per-edge permutation is needed.
inline bool triangular(Partition p, Id* ptr) {
    Id u = -1, v = -1;
    bool upper = true, lower = true;
    for (Id i = 0; i < p.m; ++i) {
        const Id a = p.a[i], b = p.b[i];
        if (a < 0 || a >= p.n || b < 0 || b >= p.n)
            throw py::value_error("Invalid COO endpoint");
        upper &= a <= b;
        lower &= a >= b;
        if ((!upper && !lower) || a < u || (a == u && b < v)) return false;
        if (u == a && v == b && !p.last) throw py::value_error(duplicate_edge);
        u = a;
        v = b;
    }
    std::fill_n(ptr, std::size_t(p.n) + 1, 0);
    for (Id i = 0; i < p.m; ++i) {
        const Id a = p.a[i], b = p.b[i];
        if (a < 0 || a >= p.n || b < 0 || b >= p.n)
            throw py::value_error("Invalid COO endpoint");
        if (i && a == p.a[i-1] && b == p.b[i-1]) continue;
        ++ptr[a+1];
        if (a != b) ++ptr[b+1];
    }
    for (Id i = 0; i < p.n; ++i) ptr[i+1] += ptr[i];
    return true;
}

inline easygraph_symmetry::Summary transpose_half(
        Partition p, const Id* ptr, Id* col, const char* src, char* dst, std::size_t stride) {
    std::vector<Id> cursor(ptr, ptr + p.n);
    easygraph_symmetry::Summary result;
    auto emit = [&](Id a, Id b, Id i) {
        if (a < 0 || a >= p.n || b < 0 || b >= p.n || cursor[a] >= ptr[a+1])
            throw py::value_error("Invalid or changing COO endpoints");
        const auto j = cursor[a]++;
        if (j > ptr[a] && col[j-1] >= b)
            throw py::value_error("COO input changed during construction");
        col[j] = b;
        if (stride == 1) dst[j] = src[i];
        else if (stride) std::memcpy(dst + j*stride, src + i*stride, stride);
    };
    for (Id i = 0; i < p.m; ++i) {
        const Id a = p.a[i], b = p.b[i];
        if (i+1 < p.m && a == p.a[i+1] && b == p.b[i+1]) continue;
        emit(a, b, i);
        if (a != b) {
            emit(b, a, i);
        } else {
            // A diagonal has one stored entry but contributes two to
            // degree. Apply the difference of squares exactly once.
            const auto d = std::int64_t(ptr[a+1] - ptr[a]);
            result.squares += 2 * d + 1;
            result.maximum = std::max(result.maximum, d + 1);
            ++result.loops;
        }
    }
    for (Id u = 0; u < p.n; ++u) {
        if (cursor[u] != ptr[u+1]) throw py::value_error("COO input changed during construction");
        const auto degree = ptr[u+1] - ptr[u];
        result.add(u, degree, false);
    }
    return result;
}

template<bool mirror_summary = false>
inline py::object collect(const py::array& sources, const py::array& targets, Id n,
                          bool directed, bool last, const py::object& weights, int workers) {
    constexpr auto limit = std::numeric_limits<Id>::max();
    const auto m = sources.size();
    if (n < 0 || m != targets.size() || m > limit)
        throw py::value_error("Invalid COO geometry");
    // Near the arc limit use the Python path's exact non-loop count.
    if (!directed && m > limit / 2) return py::none();
    const bool weighted = !weights.is_none();
    const char* src = nullptr;
    std::size_t stride = 0;
    if (weighted) {
        if (!py::isinstance<py::array>(weights)) return py::none();
        const auto data = py::reinterpret_borrow<py::array>(weights);
        const auto kind = data.dtype().kind();
        if (data.ndim() != 1 || data.size() != m || !(data.flags() & py::array::c_style) ||
            (kind != 'u' && kind != 'i' && kind != 'f')) return py::none();
        stride = data.itemsize();
        if (stride != 1 && stride != 2 && stride != 4 && stride != 8) return py::none();
        src = static_cast<const char*>(data.data());
    }
    auto* a = static_cast<const Id*>(sources.data());
    auto* b = static_cast<const Id*>(targets.data());
    py::array_t<Id> offsets(static_cast<py::ssize_t>(n) + 1);
    auto* ptr = offsets.mutable_data();
    if (!n && m) throw py::value_error("COO input has no vertices");
    const Partition parts{a, b, n, static_cast<Id>(m), directed, last, workers};
    std::vector<Span> spans;
    bool canonical = directed, grouped = directed, triangle = false;
    {
        py::gil_scoped_release release;
        // Construct offsets directly for grouped inputs, including all
        // gaps in the ID range. A shuffled column fails after a few rows.
        if (directed) {
            Id prev = -1, dest = -1;
            for (Id i = 0; i < m; ++i) {
                const Id u = a[i], v = b[i];
                if (u < 0 || u >= n || v < 0 || v >= n)
                    throw py::value_error("Invalid COO endpoint");
                if (u < prev) {
                    canonical = grouped = false;
                    break;
                }
                if (prev == u) {
                    if (dest == v && !last) throw py::value_error(duplicate_edge);
                    canonical &= dest < v;
                } else while (prev < u) ptr[++prev] = i;
                dest = v;
            }
            if (grouped)
                std::fill(ptr + (prev + 1), ptr + n + 1, static_cast<Id>(m));
        }
        if (mirror_summary) triangle = triangular(parts, ptr);
        if (!grouped && !triangle) {
            spans.resize(std::size_t(workers) * parts.runs());
            parts.intervals(spans, ptr);
        }
    }
    // CSRGraph validates and copies the original columns before use.
    if (canonical) return py::make_tuple(offsets, targets, weights);
    const auto size = ptr[n];
    py::array_t<Id> indices(size);
    auto* col = indices.mutable_data();
    py::array payload;
    char* dst = nullptr;
    if (weighted) {
        payload = py::array(py::reinterpret_borrow<py::array>(weights).dtype(),
                            py::array::ShapeContainer{size});
        dst = static_cast<char*>(payload.mutable_data());
    }
    auto mirrored = [&](const easygraph_symmetry::Summary& total) {
        py::object costs = py::none();
        if (weighted) costs = std::move(payload);
        if (n >= (1 << 15)) indices = seal(indices);
        return py::make_tuple(offsets, indices, costs, total.loops,
                              py::make_tuple(total.maximum, total.squares, total.first));
    };
    if (triangle) {
        easygraph_symmetry::Summary total;
        {
            py::gil_scoped_release release;
            total = transpose_half(parts, ptr, col, src, dst, stride);
        }
        return mirrored(total);
    }
    bool duplicate = false;
    std::vector<easygraph_symmetry::Summary> summaries(mirror_summary ? workers : 0);
    {
        py::gil_scoped_release release;
        if (!grouped) parts.scatter<true>(spans, col);
        // A worker needs only its largest run. Together the buffers never
        // exceed one key per stored arc, even if all edges share a hub.
        std::vector<Id> capacity(workers);
        std::vector<std::unique_ptr<Key[]>> storage(workers);
        for (Id t = 0; t < parts.runs(); ++t) {
            auto& cap = capacity[t % workers];
            cap = std::max(cap, ptr[parts.begin(t + 1)] - ptr[parts.begin(t)]);
        }
        for (int i = 0; i < workers; ++i) storage[i].reset(new Key[capacity[i]]);
        unsigned repeated = 0, invalid = 0;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1) reduction(|:repeated,invalid)
#endif
        for (int worker = 0; worker < workers; ++worker) {
            easygraph_symmetry::Summary local;
            Key* keys = storage[worker].get();
            for (Id t = worker; t < parts.runs(); t += workers) {
                const Id first = parts.begin(t), stop = parts.begin(t + 1);
                const auto start = ptr[first];
                if (grouped) {
                    for (Id i = start; i < ptr[stop]; ++i)
                        keys[i - start] = (Key(b[i]) << 32) | i;
                } else if (!parts.fill(t, ptr, col, keys)) {
                    invalid = 1;
                    continue;
                }
                for (Id u = first; u < stop; ++u) {
                    const auto lo = ptr[u], hi = ptr[u + 1];
                    if (lo == hi) continue;
                    auto* row = keys + (lo - start);
                    if (hi - lo > 1) std::sort(row, row + (hi - lo));
                    Id previous = -1;
                    Id degree = 0;
                    bool loop = false;
                    for (Id i = lo; i < hi; ++i) {
                        const Key item = row[i - lo];
                        const Id v = static_cast<Id>(item >> 32);
                        col[i] = v;
                        // Preserve the input bytes and its endianness.
                        if (weighted) {
                            const auto pos = static_cast<std::uint32_t>(item);
                            if (stride == 1) dst[i] = src[pos];
                            else std::memcpy(dst + i*stride, src + pos*stride, stride);
                        }
                        if (mirror_summary) {
                            degree += v != previous;
                            loop |= v == u;
                        }
                        repeated |= v == previous;
                        previous = v;
                    }
                    if (mirror_summary) local.add(u, degree + std::int64_t(loop), loop);
                }
            }
            if (mirror_summary) summaries[worker] = local;
        }
        if (invalid) throw py::value_error("COO input changed during construction");
        duplicate = repeated != 0;
        if (duplicate && last) {
            Id out = 0;
            for (Id u = 0; u < n; ++u) {
                const auto lo = ptr[u], hi = ptr[u + 1];
                ptr[u] = out;
                for (Id i = lo; i < hi; ++i) {
                    if (i + 1 < hi && col[i] == col[i + 1]) continue;
                    col[out] = col[i];
                    if (weighted && out != i)
                        std::memcpy(dst + out*stride, dst + i*stride, stride);
                    ++out;
                }
            }
            ptr[n] = out;
        }
    }
    if (duplicate && !last) throw py::value_error(duplicate_edge);
    if (duplicate) {
        indices.resize({ptr[n]});
        if (weighted) payload.resize({ptr[n]});
    }
    if (mirror_summary) {
        // Workers own interleaved tiles. Their first nonempty vertex is
        // local to each worker, so take the minimum across workers.
        easygraph_symmetry::Summary total;
        for (const auto& part : summaries) {
            total.loops += part.loops;
            total.maximum = std::max(total.maximum, part.maximum);
            total.squares += part.squares;
            if (part.first >= 0 && (total.first < 0 || part.first < total.first))
                total.first = part.first;
        }
        return mirrored(total);
    }
    if (weighted) return py::make_tuple(offsets, indices, payload);
    return py::make_tuple(offsets, indices, py::none());
}
}  // namespace easygraph_coo
