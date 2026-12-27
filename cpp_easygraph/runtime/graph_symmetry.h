#pragma once

// Exact reciprocal checks on sorted, zero-based CSR, without a transpose.
// The caller first verifies the row offsets and the array lengths.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <numeric>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && !defined(__CUDACC__) && \
    ((defined(__clang__) && __clang_major__ >= 12) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 9))
#include <immintrin.h>
#define EASYGRAPH_NARROW_SYMMETRY 1
#endif

namespace easygraph_symmetry {
using Offset = std::int32_t;
using Index = std::int64_t;

enum Error { ok, order, missing, mismatch };

struct Summary {
    Index maximum = 0, squares = 0, first = -1, loops = 0;
    Error error = ok;

    void add(Offset u, Index degree, bool loop) {
        loops += loop;
        if (degree && first < 0) first = u;
        maximum = std::max(maximum, degree);
        squares += degree * degree;
    }
};

// A worker owns *destination* rows [lo, hi). For every u, match its
// upper-triangle entries against the next unmatched lower-triangle entry
// of each destination. Only the owner reads or advances a row's cursor.
// Source rows can therefore be visited concurrently without atomics.
template <class Before, class Claim>
Error scan_upper(Summary& result, const Offset* ptr, const Offset* dst, Offset n,
                 Offset lo, Offset hi, Offset* cursor, Before before, Claim claim) {
    for (Offset u = 0; u < hi; ++u) {
        const Offset stop = ptr[u+1];
        Offset i;
        if (u < lo) {
            // Another worker checks the full row order. Bound this search
            // explicitly even if the caller supplied an unsorted row.
            i = ptr[u];
            if (i == stop || dst[stop-1] < lo) continue;
            Offset right = stop - 1;
            while (i < right) {
                const auto mid = i + (right - i) / 2;
                if (dst[mid] < lo) i = mid + 1;
                else right = mid;
            }
        } else {
            const auto status = before(u);
            if (status != ok) return status;
            // Every claim on u by a smaller vertex has now been made.
            // Check the final row bound once here. The global bound below
            // protects every load, even when the input lacks a reverse arc.
            i = cursor[u];
            if (i > stop) return missing;
        }
        bool loop = false;
        Offset previous = std::max(u, lo) - 1;
        for (; i < stop; ++i) {
            const auto v = dst[i];
            if (v >= hi) break;
            if (v <= previous) return order;
            previous = v;
            const auto status = claim(u, v, i);
            if (status != ok) return status;
            if (v == u) loop = true;
        }
        if (u >= lo) {
            // The owner checks the remaining suffix, including its join
            // with the preceding block. Other workers check the partners.
            for (; i < stop; ++i) {
                const auto v = dst[i];
                if (v <= previous || v >= n) return order;
                previous = v;
            }
            result.add(u, Index(stop) - ptr[u] + loop, loop);
        }
    }
    return ok;
}

template <class T, bool Costs = true, bool Sparse = false>
Error check_block(Summary& result, const Offset* ptr, const Offset* dst,
                  const T* weights, Offset n, Offset lo, Offset hi,
                  Offset* cursor) {
    // Separate random destination loads from comparisons. The queue spans
    // short rows as well as hubs. Use at most 1.5 KiB per worker.
    struct Pair { Offset source, position, partner; };
#if defined(__APPLE__) && defined(__aarch64__)
    constexpr Index depth = Costs ? 64 : 128;
#else
    constexpr Index depth = 64;
#endif
    Pair pending[depth];
    Index count = 0;
    const Offset m = ptr[n];
    auto verify = [&](const Pair& item) {
        if (dst[item.partner] != item.source) return missing;
        if (Costs && weights && weights[item.position] != weights[item.partner]) {
            // The queue can drain before the destination's cursor is checked.
            // An entry borrowed from the next row is a missing reverse arc.
            const auto v = dst[item.position];
            return item.partner >= ptr[v + 1] ? missing : mismatch;
        }
        return ok;
    };

    for (Offset u = 0; u < hi; ++u) {
        const Offset stop = ptr[u+1];
        if (Sparse && ptr[u] == stop) {
            if (stop == m) break;
            continue;
        }
        Offset i;
        if (u < lo) {
            // Another worker checks the full row order. Bound this search
            // explicitly even if the caller supplied an unsorted row.
            i = ptr[u];
            if (i == stop || dst[stop-1] < lo) continue;
            Offset right = stop - 1;
            while (i < right) {
                const auto mid = i + (right - i) / 2;
                if (dst[mid] < lo) i = mid + 1;
                else right = mid;
            }
        } else {
            // Every claim on u by a smaller vertex has now been made.
            // Check the final row bound once here. The global bound below
            // protects every load, even when the input lacks a reverse arc.
            i = cursor[Sparse ? ptr[u] : u];
            if (i > stop) return missing;
        }
        bool loop = false;
        Offset previous = std::max(u, lo) - 1;
        for (; i < stop; ++i) {
            const auto v = dst[i];
            if (v >= hi) break;
            if (v <= previous) return order;
            if (Sparse && ptr[v] == ptr[v+1]) return missing;
            auto& next = cursor[Sparse ? ptr[v] : v];
            if (next >= m) return missing;
            previous = v;
            const auto j = next++;
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(dst + j);
            if (Costs && weights) __builtin_prefetch(weights + j);
#endif
            auto& slot = pending[count % depth];
            if (count >= depth) {
                const auto error = verify(slot);
                if (error != ok) return error;
            }
            slot = Pair{u, i, j};
            ++count;
            if (v == u) loop = true;
        }
        if (u >= lo) {
            // The owner checks the remaining suffix, including its join
            // with the preceding block. Other workers check the partners.
            for (; i < stop; ++i) {
                const auto v = dst[i];
                if (v <= previous || v >= n) return order;
                previous = v;
            }
            result.add(u, Index(stop) - ptr[u] + loop, loop);
        }
    }
    for (Index i = count - std::min(count, depth); i < count; ++i) {
        const auto error = verify(pending[i % depth]);
        if (error != ok) return error;
    }
    return ok;
}

// Destination buckets keep the cursor working set small for graphs with
// many scattered edges. A 32-bit entry packs the source and the low bits
// of the destination. One further byte holds a cost when needed.
// All entries for a destination retain their original source order.
template <bool Weighted>
Error bucketed(Summary& result, const Offset* ptr, const Offset* dst,
               const std::uint8_t* costs, Offset n, Offset lo, Offset hi,
               Offset* cursor, int workers) {
    if (lo >= hi) return ok;
    constexpr int shift = 9, mask = (1 << shift) - 1;
    constexpr int width = Weighted ? 5 : 4;
    const Offset start = lo >> shift;
    const Offset buckets = ((hi - 1) >> shift) - start + 1;
    // Limit the extra storage across all workers to 64 MiB and to at
    // most one eighth of the size of the int32 destination column.
    const auto budget = std::min<std::size_t>(64U << 20, ptr[n] / 2);
    const auto stride = std::min<std::size_t>(16384, budget / workers / buckets / width);
    auto fallback = [&] { return check_block(result, ptr, dst, costs, n, lo, hi, cursor); };
    if (n > (1 << (32 - shift)) || stride < 64) return fallback();
    std::unique_ptr<unsigned char[]> data(new (std::nothrow) unsigned char[width * stride * buckets]);
    std::unique_ptr<int[]> used(new (std::nothrow) int[buckets]());
    if (!data || !used) return fallback();
    auto flush = [&](Offset bucket) {
        const Offset base = bucket << shift;
        const Offset slot = bucket - start;
        const int count = used[slot];
        if (!count) return ok;
        const auto* entries = data.get() + slot * stride * width;
        constexpr int depth = 64;
        Offset positions[depth];
        unsigned missing_arc = 0, wrong_cost = 0;
        auto produce = [&](int i) {
            std::uint32_t code;
            std::memcpy(&code, entries + i * width, 4);
            const Offset v = base + (code & mask);
            const Offset j = cursor[v];
            if (j >= ptr[v + 1]) return false;
            positions[i % depth] = j;
            cursor[v] = j + 1;
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(dst + j);
            if (Weighted) __builtin_prefetch(costs + j);
#endif
            return true;
        };
        auto consume = [&](int i) {
            const Offset j = positions[i % depth];
            const auto* entry = entries + i * width;
            std::uint32_t code;
            std::memcpy(&code, entry, 4);
            missing_arc |= std::uint32_t(dst[j]) ^ (code >> shift);
            if (Weighted) wrong_cost |= costs[j] ^ entry[4];
        };
        // Fill the prefetch queue, drain one slot before recycling
        // it, then check every remaining reciprocal, even in short runs.
        const int pre = std::min(count, depth);
        for (int i = 0; i < pre; ++i)
            if (!produce(i)) return missing;
        for (int i = depth; i < count; ++i) {
            consume(i - depth);
            if (!produce(i)) return missing;
        }
        for (int i = count - pre; i < count; ++i) consume(i);
        used[slot] = 0;
        return missing_arc ? missing : wrong_cost ? mismatch : ok;
    };
    auto before = [&](Offset u) {
        // All sources preceding this bucket have now been visited.
        return u == lo || !(u & mask) ? flush(u >> shift) : ok;
    };
    auto claim = [&](Offset u, Offset v, Offset i) {
        if (u >= lo && (v >> shift) == (u >> shift)) {
            // A later row in the current bucket will read its cursor soon.
            const auto j = cursor[v];
            if (j >= ptr[v + 1] || dst[j] != u) return missing;
            if (Weighted && costs[j] != costs[i]) return mismatch;
            cursor[v] = j + 1;
            return ok;
        }
        const Offset bucket = v >> shift;
        const int slot = bucket - start;
        auto& size = used[slot];
        const std::uint32_t code = (std::uint32_t(u) << shift) | (v & mask);
        auto* entry = data.get() + (slot * stride + size) * width;
        std::memcpy(entry, &code, 4);
        if (Weighted) entry[4] = costs[i];
        return std::size_t(++size) == stride ? flush(bucket) : ok;
    };
    return scan_upper(result, ptr, dst, n, lo, hi, cursor, before, claim);
}

#if defined(EASYGRAPH_NARROW_SYMMETRY)
namespace narrow {
struct Block {
    Summary summary;
    Index upper = 0;
    bool valid = false;
};

__attribute__((target("avx512f")))
inline __m512i lane_bytes(const std::uint8_t* costs, Offset m, __m512i ids, __mmask16 lanes) {
    const auto limit = _mm512_set1_epi32(m - 4);
    auto start = _mm512_mask_mov_epi32(ids, _mm512_cmpgt_epi32_mask(ids, limit), limit);
    const auto words = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), lanes, start, costs, 1);
    const auto shift = _mm512_maskz_slli_epi32(lanes, _mm512_sub_epi32(ids, start), 3);
    return _mm512_and_si512(_mm512_maskz_srlv_epi32(lanes, words, shift), _mm512_set1_epi32(255));
}

template <bool Weighted>
__attribute__((target("avx512f,popcnt")))
inline bool partners(const Offset* ptr, const Offset* dst, const std::uint8_t* costs, Offset m,
                     __m512i u, __m512i v, __m512i pos, __mmask16 upper) {
    if (!upper) return true;
    auto zero = _mm512_setzero_si512();
    auto index = _mm512_mask_i32gather_epi32(zero, upper, v, ptr, 4);
    const auto end = _mm512_mask_i32gather_epi32(zero, upper, v, ptr + 1, 4);
    auto pending = upper;
    auto matched = zero;
    for (int iter = 0; pending && iter < 16; ++iter) {
        if (_mm512_mask_cmpge_epi32_mask(pending, index, end)) return false;
        auto keys = _mm512_mask_i32gather_epi32(zero, pending, index, dst, 4);
        if (_mm512_mask_cmpgt_epi32_mask(pending, keys, u)) return false;
        auto hit = _mm512_mask_cmpeq_epi32_mask(pending, keys, u);
        matched = _mm512_mask_mov_epi32(matched, hit, index);
        pending &= ~hit;
        index = _mm512_add_epi32(index, _mm512_set1_epi32(1));
    }
    if (pending) return false;
    if (Weighted && _mm512_mask_cmpneq_epi32_mask(upper,
            lane_bytes(costs, m, pos, upper), lane_bytes(costs, m, matched, upper)))
        return false;
    return true;
}

// All rows are strictly increasing. Each upper-triangle entry must
// have its own distinct matching lower entry. Their total counts must
// agree. A diagonal entry matches itself and counts twice in the degree.
template <bool Pack, bool Weighted>
__attribute__((target("avx512f,popcnt")))
inline Block short_rows(const Offset* ptr, const Offset* dst, const std::uint8_t* costs,
                        Offset lo, Offset hi, Offset n) {
    alignas(64) Offset rows[32], cols[32], ids[32];
    Block out;
    auto& result = out.summary;
    const auto zero = _mm512_setzero_si512();
    const auto one = _mm512_set1_epi32(1);
    const auto last = _mm512_set1_epi32(n);
    const auto lanes = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const auto m = ptr[n];
    int count = 0;
    for (Index base = lo; base < hi; base += 16) {
        const __mmask16 mask = hi - base >= 16 ? 0xffffu : ((1u << (hi - base)) - 1);
        auto u = _mm512_add_epi32(lanes, _mm512_set1_epi32(static_cast<int>(base)));
        auto cur = _mm512_maskz_loadu_epi32(mask, ptr + base);
        auto end = _mm512_maskz_loadu_epi32(mask, ptr + base + 1);
        auto degree = _mm512_sub_epi32(end, cur);
        if (_mm512_cmpgt_epi32_mask(degree, _mm512_set1_epi32(16))) return out;
        auto active = _mm512_cmplt_epi32_mask(cur, end);
        if (result.first < 0 && active) result.first = base + __builtin_ctz(active);
        auto previous = _mm512_set1_epi32(-1);
        __mmask16 loops = 0;
        while (active) {
            auto v = _mm512_mask_i32gather_epi32(zero, active, cur, dst, 4);
            if (_mm512_mask_cmple_epi32_mask(active, v, previous) ||
                _mm512_mask_cmpge_epi32_mask(active, v, last)) return out;
            loops |= _mm512_mask_cmpeq_epi32_mask(active, v, u);
            auto upper = _mm512_mask_cmpgt_epi32_mask(active, v, u);
            out.upper += __builtin_popcount(upper);
            if (Pack) {
                _mm512_mask_compressstoreu_epi32(rows + count, upper, u);
                _mm512_mask_compressstoreu_epi32(cols + count, upper, v);
                if (Weighted) _mm512_mask_compressstoreu_epi32(ids + count, upper, cur);
                count += __builtin_popcount(upper);
                if (count >= 16) {
                    if (!partners<Weighted>(ptr,dst,costs,m,_mm512_load_si512(rows),_mm512_load_si512(cols),
                            Weighted ? _mm512_load_si512(ids) : zero,0xffff)) return out;
                    count -= 16;
                    const __mmask16 rest = (1u << count) - 1;
                    _mm512_mask_store_epi32(rows,rest,_mm512_maskz_load_epi32(rest,rows+16));
                    _mm512_mask_store_epi32(cols,rest,_mm512_maskz_load_epi32(rest,cols+16));
                    if (Weighted) _mm512_mask_store_epi32(ids,rest,_mm512_maskz_load_epi32(rest,ids+16));
                }
            } else if (!partners<Weighted>(ptr,dst,costs,m,u,v,cur,upper)) return out;
            previous = v;
            cur = _mm512_mask_add_epi32(cur,active,cur,one);
            active = _mm512_cmplt_epi32_mask(cur,end);
        }
        result.loops += __builtin_popcount(loops);
        degree = _mm512_mask_add_epi32(degree,loops,degree,one);
        result.maximum = std::max<Index>(result.maximum,_mm512_reduce_max_epi32(degree));
        result.squares += _mm512_reduce_add_epi32(_mm512_mullo_epi32(degree,degree));
    }
    if (Pack && count) {
        const __mmask16 tail = (1u << count)-1;
        if (!partners<Weighted>(ptr,dst,costs,m,_mm512_maskz_load_epi32(tail,rows),
                _mm512_maskz_load_epi32(tail,cols),Weighted?_mm512_maskz_load_epi32(tail,ids):zero,tail)) return out;
    }
    out.valid = true;
    return out;
}

template<bool Pack>
inline bool sparse(const Offset* ptr, const Offset* dst,const std::uint8_t* costs,Offset n,int workers,Summary& answer) {
    if (n<=0 || ptr[n]<4 || !__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("popcnt")) return false;
    std::vector<Block> blocks(workers);
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for if(workers>1) num_threads(workers) schedule(static)
#endif
    for (int k = 0; k < workers; ++k) {
        const Offset lo = Index(n) * k / workers, hi = Index(n) * (k + 1) / workers;
        blocks[k] = costs ? short_rows<Pack,true>(ptr,dst,costs,lo,hi,n)
                          : short_rows<Pack,false>(ptr,dst,nullptr,lo,hi,n);
    }
    Index upper=0;
    Summary total;
    for(auto& b:blocks) {
        if(!b.valid) return false;
        upper+=b.upper;
        total.maximum=std::max(total.maximum,b.summary.maximum);
        total.squares+=b.summary.squares;
        total.loops+=b.summary.loops;
        if(total.first<0)total.first=b.summary.first;
    }
    if(upper*2+total.loops!=ptr[n])return false;
    answer=total;
    return true;
}
}  // namespace narrow
#endif

// A sample chooses a validator, never whether to accept a graph. A
// malformed sampled column also goes through the ordinary full check.
// Offsets and lengths were verified by the CSR reader before entry here.
enum class Strategy { cursor, tiled, narrow, packed };

inline Strategy choose(const Offset* ptr, const Offset* dst, Offset n) {
    const auto m = ptr[n];
    if (n < (1 << 18) || m < n) return Strategy::cursor;
    const bool candidate = n <= (1 << 22) && m >= Index(n) * 48;
#if defined(EASYGRAPH_NARROW_SYMMETRY)
    bool small = m <= Index(n) * 8 && __builtin_cpu_supports("avx512f") &&
                 __builtin_cpu_supports("popcnt");
#else
    bool small = false;
#endif
    if (!candidate && !small) return Strategy::cursor;
    // We need only the fraction of nonlocal edges, not the exact
    // distribution of row widths. Sampling by edge also detects hubs.
    int far = 0, total = 0;
    const Index stride = std::max<Index>(1, m / 2048);
    for (Index i = 0; i < m; i += stride) {
        const auto u = std::upper_bound(ptr, ptr + Index(n) + 1, i) - ptr - 1;
        const auto distance = Index(u) - dst[i];
        far += distance > n / 128 || distance < -(n / 128);
        if (ptr[u + 1] - ptr[u] > 16) small = false;
        ++total;
    }
    if (small && far * 100 <= total * 15) return Strategy::narrow;
    // With very short, widely separated rows, consolidate the few
    // upper-triangular edges before the random reverse lookups.
    if (small && n >= (1 << 22) && m <= Index(n) * 3 && far * 4 <= total * 3)
        return Strategy::packed;
    if (candidate && far * 100 >= total * 40) return Strategy::tiled;
    return Strategy::cursor;
}

template <class T>
Summary check(const Offset* ptr, const Offset* dst, const T* weights,
              Offset n, int workers) {
    // Byte costs and unit columns have already been summarized during
    // graph construction. For wider columns compare adjacent spans once
    // instead of issuing a random cost load for every reciprocal edge.
    // Reject uneven endpoints early. Only a complete byte comparison can
    // select the structural pass. NaNs must still compare unequal, and
    // different encodings of zero keep using the numeric comparison.
    const auto arcs = ptr[n];
    if (!arcs) return {};
    if (weights && sizeof(T) > 1 && arcs >= (1 << 16) &&
        weights[0] == weights[1] && weights[0] == weights[arcs / 2] &&
        weights[0] == weights[arcs - 1] &&
        std::memcmp(weights, weights + 1, (std::size_t(arcs) - 1) * sizeof(T)) == 0)
        weights = nullptr;
    bool consider_buckets = !weights || sizeof(T) == 1;
#if defined(__APPLE__) && defined(__aarch64__)
    // On Apple silicon the topology-only pass benefits from direct
    // lookahead across the entire tiled range. Only varying byte costs
    // still benefit from grouping both random loads.
    if (!weights) consider_buckets = false;
#endif
    const auto strategy = consider_buckets ? choose(ptr, dst, n) : Strategy::cursor;
#if defined(EASYGRAPH_NARROW_SYMMETRY)
    if (strategy == Strategy::narrow || strategy == Strategy::packed) {
        Summary checked;
        const auto* raw = reinterpret_cast<const std::uint8_t*>(weights);
        const bool valid = strategy == Strategy::packed
            ? narrow::sparse<true>(ptr, dst, raw, n, workers, checked)
            : narrow::sparse<false>(ptr, dst, raw, n, workers, checked);
        if (valid)
            return checked;
        // Rejects and exceptional rows take the exact portable path, which
        // reports the reason and also handles widths not seen in the sample.
    }
#endif
    const bool buckets = strategy == Strategy::tiled;
    // Nonempty rows have distinct starting offsets, even with isolates
    // between them. Use those offsets as slots when arcs are fewer than rows.
    const bool sparse = arcs < n;
    std::unique_ptr<Offset[]> cursor(new Offset[std::min(n, arcs)]);
    if (sparse) std::iota(cursor.get(), cursor.get() + arcs, 0);
    else std::copy_n(ptr, n, cursor.get());
    std::vector<Summary> parts(workers);
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
#endif
    for (int k = 0; k < workers; ++k) {
        const Offset lo = Index(n) * k / workers;
        const Offset hi = Index(n) * (k + 1) / workers;
        Summary local;
        if (sparse) {
            local.error = check_block<T, true, true>(local, ptr, dst, weights, n, lo, hi, cursor.get());
        } else if (buckets) {
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(weights);
            local.error = weights
                ? bucketed<true>(local, ptr, dst, bytes, n, lo, hi, cursor.get(), workers)
                : bucketed<false>(local, ptr, dst, nullptr, n, lo, hi, cursor.get(), workers);
        } else {
            local.error = weights
                ? check_block(local, ptr, dst, weights, n, lo, hi, cursor.get())
                : check_block<T, false>(local, ptr, dst, nullptr, n, lo, hi, cursor.get());
        }
        parts[k] = local;
    }
    Summary result;
    for (const auto& part : parts) {
        if (part.error != ok) return part;
        result.maximum = std::max(result.maximum, part.maximum);
        result.squares += part.squares;
        result.loops += part.loops;
        if (result.first < 0) result.first = part.first;
    }
    return result;
}

}  // namespace easygraph_symmetry

#undef EASYGRAPH_NARROW_SYMMETRY
