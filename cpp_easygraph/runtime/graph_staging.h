#pragma once

// A host-only option for the transfer of large contiguous int32 columns.
// CPU dispatch below keeps the ordinary build and non-x86 wheels portable.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <pybind11/numpy.h>

#if defined(__x86_64__) && !defined(_MSC_VER) && \
    ((defined(__clang__) && __clang_major__ >= 10) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 9))
#include <immintrin.h>

namespace easygraph_staging {

__attribute__((target("avx512f")))
inline __m512i positions(const std::int32_t* input, __mmask16 mask) {
    return _mm512_maskz_loadu_epi32(mask, input);
}

// Saturate instead of truncating 64-bit positions. The unsigned range
// check below rejects both endpoints of int32 (n <= INT32_MAX), including
// a negative signed interpretation of an out-of-range uint64.
__attribute__((target("avx512f")))
inline __m512i positions(const std::int64_t* input, __mmask16 mask) {
    const auto low = _mm512_cvtsepi64_epi32(
        _mm512_maskz_loadu_epi64(static_cast<__mmask8>(mask), input));
    auto high = _mm256_setzero_si256();
    if (mask >> 8)
        high = _mm512_cvtsepi64_epi32(
            _mm512_maskz_loadu_epi64(static_cast<__mmask8>(mask >> 8), input + 8));
    return _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1);
}

// Row validation and ownership transfer share the same read. The first
// element of a row may be smaller than its predecessor. One bit per entry
// marks these positions inside a 16K-element tile. Empty rows can repeat
// a mark. A row spanning several tiles carries its last value to the next
// tile. All lanes, including row starts, still have to be in [0, n).
template <typename Position, bool Copy = true>
__attribute__((target("avx512f")))
inline unsigned copy_checked(const std::int32_t* ptr, const Position* src,
                             std::int32_t* dst, int n, int first, int last) {
    constexpr int tile = 16384;
    const auto limit = _mm512_set1_epi32(n);
    auto previous = _mm512_set1_epi32(-1);
    unsigned invalid = 0;
    int u = first;
    for (std::int64_t base = ptr[first]; base < ptr[last]; base += tile) {
        const int count = static_cast<int>(
            std::min<std::int64_t>(tile, ptr[last] - base));
        std::uint16_t starts[tile / 16] = {};
        for (; u < last && ptr[u] < base + count; ++u) {
            const auto j = static_cast<unsigned>(ptr[u] - base);
            starts[j >> 4] |= std::uint16_t(1u << (j & 15));
        }
        int j = 0;
        for (; j <= count - 16; j += 16) {
            const auto v = positions(src + base + j, 0xffff);
            if (Copy) _mm512_storeu_si512(dst + base + j, v);
            const auto pred = _mm512_alignr_epi32(v, previous, 15);
            invalid |= _mm512_cmpge_epu32_mask(v, limit);
            invalid |= _mm512_cmple_epi32_mask(v, pred) & ~starts[j >> 4];
            previous = v;
        }
        if (j < count) {
            const unsigned active = (1u << (count - j)) - 1;
            const auto v = positions(src + base + j, active);
            if (Copy) _mm512_mask_storeu_epi32(dst + base + j, active, v);
            const auto pred = _mm512_alignr_epi32(v, previous, 15);
            invalid |= active & (_mm512_cmpge_epu32_mask(v, limit) |
                                (_mm512_cmple_epi32_mask(v, pred) & ~starts[j >> 4]));
        }
    }
    return invalid;
}

inline bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("popcnt");
}

// A warp stores a bitmap and an offset into the nonzero gap payload.
// For lane 0 store the first value, elsewhere store value - prev - 1.
// Vector arithmetic wraps modulo 2^32, including at row boundaries.
// Split stores every low half, then only the nonzero high halves.
template <bool Split>
__attribute__((target("avx512f,popcnt")))
inline std::size_t encode(const std::int32_t* data, std::uint8_t* out,
                          std::size_t groups) {
    auto* low = out + groups * 8;
    auto* payload = low + (Split ? groups * 64 : 0);
    std::uint32_t offset = 0;
    const auto zero = _mm512_setzero_si512();
    const auto ones = _mm512_set1_epi32(-1);
    for (std::size_t i = 0; i < groups; ++i) {
        const auto a = _mm512_loadu_si512(data + i * 32);
        const auto b = _mm512_loadu_si512(data + i * 32 + 16);
        auto d = _mm512_sub_epi32(_mm512_add_epi32(a, ones),
                                  _mm512_alignr_epi32(a, ones, 15));
        auto e = _mm512_sub_epi32(_mm512_add_epi32(b, ones),
                                  _mm512_alignr_epi32(b, a, 15));
        if (Split) {
            _mm512_mask_cvtepi32_storeu_epi16(low + i * 64, 0xffff, d);
            _mm512_mask_cvtepi32_storeu_epi16(low + i * 64 + 32, 0xffff, e);
            d = _mm512_srli_epi32(d, 16);
            e = _mm512_srli_epi32(e, 16);
        }
        const unsigned left = _mm512_cmpneq_epi32_mask(d, zero);
        const unsigned right = _mm512_cmpneq_epi32_mask(e, zero);
        const std::uint32_t header[] = {left | (right << 16), offset};
        std::memcpy(out + i * 8, header, sizeof(header));
        const unsigned mid = offset + __builtin_popcount(left);
        if (Split) {
            // Write exactly the occupied halfwords, even for the final block.
            _mm512_mask_cvtepi32_storeu_epi16(
                payload + offset * 2, (1u << __builtin_popcount(left)) - 1,
                _mm512_maskz_compress_epi32(left, d));
            _mm512_mask_cvtepi32_storeu_epi16(
                payload + mid * 2, (1u << __builtin_popcount(right)) - 1,
                _mm512_maskz_compress_epi32(right, e));
        } else {
            _mm512_mask_compressstoreu_epi32(payload + offset * 4, left, d);
            _mm512_mask_compressstoreu_epi32(payload + mid * 4, right, e);
        }
        offset = mid + __builtin_popcount(right);
    }
    return Split ? groups * 72 + offset * 2 : groups * 8 + offset * 4;
}

inline bool packing_available() { return available(); }
#define EASYGRAPH_HAVE_GAP_PACKER
#else
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__) && \
    (defined(__clang__) || defined(__GNUC__))
#include <arm_neon.h>
#define EASYGRAPH_HAVE_GAP_PACKER
#endif

namespace easygraph_staging {
// Only the x86 path provides copy_checked. ARM validation uses
// graph_order_check.h independently of the transfer encoder.
inline bool available() { return false; }
template <typename Position, bool Copy = true>
inline unsigned copy_checked(const std::int32_t*, const Position*,
                             std::int32_t*, int, int, int) {
    return 1;
}

#ifdef EASYGRAPH_HAVE_GAP_PACKER
inline bool packing_available() { return true; }

// Compact eight unsigned gaps in input order. The indices address the
// bytes of two NEON vectors. Split packets take only the two low bytes
// of each remaining high half. Unused slots select zero.
template <unsigned Bytes>
struct GapOrder {
    alignas(16) std::uint8_t table[256][8 * Bytes];
    std::uint8_t size[256];
    GapOrder() {
        std::memset(table, 0xff, sizeof(table));
        for (unsigned mask = 0; mask < 256; ++mask) {
            unsigned n = 0;
            for (unsigned i = 0; i < 8; ++i) {
                if (!(mask & (1u << i))) continue;
                for (unsigned k = 0; k < Bytes; ++k)
                    table[mask][n++] = i * 4 + k;
            }
            size[mask] = static_cast<std::uint8_t>(n / Bytes);
        }
    }
};

template <bool Split>
inline std::size_t encode(const std::int32_t* data, std::uint8_t* out,
                          std::size_t groups) {
    constexpr unsigned bytes = Split ? 2 : 4;
    static const GapOrder<bytes> order;
    auto* low = out + groups * 8;
    auto* payload = low + (Split ? groups * 64 : 0);
    std::uint32_t offset = 0;
    const uint32x4_t a = {1u, 2u, 4u, 8u};
    const auto b = vshlq_n_u32(a, 4);
    const auto one = vdupq_n_u32(1);
    // A full vector store may extend past the compacted tail. Use
    // bounded scratch and copy only the valid bytes to the caller.
    constexpr std::size_t block = 64;
    for (std::size_t base = 0; base < groups; base += block) {
        alignas(16) std::uint8_t packed[32 * bytes * block];
        unsigned fill = 0;
        const auto end = std::min(base + block, groups);
        for (std::size_t i = base; i < end; ++i) {
            // Each warp starts at an absolute value. Unsigned subtraction
            // preserves both signed extremes and row-boundary wrap.
            auto previous = vdupq_n_u32(~0u);
            unsigned bitmap = 0;
            const auto start = offset + fill;
            for (int j = 0; j < 4; ++j) {
                const auto* src = data + i * 32 + j * 8;
                const auto x = vreinterpretq_u32_s32(vld1q_s32(src));
                const auto y = vreinterpretq_u32_s32(vld1q_s32(src + 4));
                auto u = vsubq_u32(vsubq_u32(x, one), vextq_u32(previous, x, 3));
                auto v = vsubq_u32(vsubq_u32(y, one), vextq_u32(x, y, 3));
                previous = y;
                if (Split) {
                    const auto halves = vcombine_u16(vmovn_u32(u), vmovn_u32(v));
                    std::memcpy(low + i * 64 + j * 16, &halves, 16);
                    u = vshrq_n_u32(u, 16);
                    v = vshrq_n_u32(v, 16);
                }
                const auto left = vandq_u32(a, vtstq_u32(u, u));
                const auto right = vandq_u32(b, vtstq_u32(v, v));
                const auto mask = vaddvq_u32(vorrq_u32(left, right));
                bitmap |= mask << (j * 8);
                const auto* row = order.table[mask];
                uint8x16x2_t input = {{vreinterpretq_u8_u32(u), vreinterpretq_u8_u32(v)}};
                auto* p = packed + fill * bytes;
                vst1q_u8(p, vqtbl2q_u8(input, vld1q_u8(row)));
                if (!Split)
                    vst1q_u8(p + 16, vqtbl2q_u8(input, vld1q_u8(row + 16)));
                fill += order.size[mask];
            }
            const std::uint32_t header[] = {bitmap, start};
            std::memcpy(out + i * 8, header, sizeof(header));
        }
        std::memcpy(payload + offset * bytes, packed, fill * bytes);
        offset += fill;
    }
    return Split ? groups * 72 + offset * 2 : groups * 8 + offset * 4;
}
#endif
#endif

#ifdef EASYGRAPH_HAVE_GAP_PACKER
#undef EASYGRAPH_HAVE_GAP_PACKER
template <bool Split>
inline std::size_t pack(const pybind11::array& src, pybind11::array& dst) {
    namespace py = pybind11;
    // No conversions. In particular do not write to an implicit temporary.
    if (src.ndim() != 1 || dst.ndim() != 1 ||
        !(src.flags() & py::array::c_style) || !(dst.flags() & py::array::c_style) ||
        !py::array_t<std::int32_t>::check_(src) ||
        !py::array_t<std::uint8_t>::check_(dst) || !dst.writeable() ||
        !src.size() || src.size() % 32 || src.size() > (1 << 24) ||
        dst.size() < (src.size() / 32) * 136)
        throw py::value_error("Invalid column staging buffers");
    const auto a = reinterpret_cast<std::uintptr_t>(src.data());
    const auto b = reinterpret_cast<std::uintptr_t>(dst.data());
    if (a % alignof(std::int32_t) ||
        (a <= b ? b - a < std::size_t(src.nbytes()) :
                  a - b < std::size_t(dst.nbytes())))
        throw py::value_error("Expected aligned and disjoint staging buffers");
    const auto* data = static_cast<const std::int32_t*>(src.data());
    auto* out = static_cast<std::uint8_t*>(dst.mutable_data());
    const auto groups = static_cast<std::size_t>(src.size() / 32);
    py::gil_scoped_release release;
    return encode<Split>(data, out, groups);
}

inline void bind(pybind11::module_& module) {
    if (packing_available()) {
        module.def("_graph_pack_offsets", &pack<false>,
                   pybind11::arg("source").noconvert(),
                   pybind11::arg("staging").noconvert());
        module.def("_graph_pack_split_offsets", &pack<true>,
                   pybind11::arg("source").noconvert(),
                   pybind11::arg("staging").noconvert());
    }
}
#else
inline void bind(pybind11::module_&) {}
#endif
}  // namespace easygraph_staging
