#pragma once

// Stable integer relabeling for sparse edge tables. Preserve all integer
// bits, including labels outside the exactly representable FP64 range.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <pybind11/numpy.h>

namespace easygraph_labels {
namespace py = pybind11;
using Slot = std::uint32_t;
using Id = std::int32_t;

// A dense run may have a few distant endpoints, including original IDs
// outside the exact FP64 range. Try a bounded integer lookup table before
// sorting. The sample chooses a window only. Every endpoint is checked.
template <class T, class Key>
py::object window(const Key* keys, Slot size, Key high) {
    constexpr unsigned samples = 64, limit = 32;
    if (size < 4096) return py::none();
    const Slot n = 2 * size;
    const Slot maximum = std::min<std::uint64_t>(std::uint64_t(n) * 2, 1u << 25);
    Key probe[samples];
    for (unsigned k = 0; k < samples; ++k)
        probe[k] = keys[(std::uint64_t(k * 2 + 1) * n) / (2 * samples)];
    std::sort(probe, probe + samples);
    const Key lo = probe[3], hi = probe[samples - 4];
    if (hi - lo >= maximum) return py::none();
    // For a narrow sample, shrink the scratch table to the actual integer
    // span when possible. The loads here are contiguous, even for a strided
    // two-column input. On scattered keys we skip the pass entirely.
    Key low = probe[0], top = probe[samples - 1];
    if (top - low < maximum) {
        py::gil_scoped_release release;
        for (Slot k = 0; k < n; ++k) {
            low = std::min(low, keys[k]);
            top = std::max(top, keys[k]);
        }
    }
    Slot width = maximum;
    const Key middle = lo + ((hi - lo) >> 1);
    Key first = middle > width / 2 ? middle - width / 2 : 0;
    first = std::min(first, std::numeric_limits<Key>::max() - (width - 1));

    if (top - low < maximum) {
        first = low;
        width = Slot(top - low + 1);
    }
    std::unique_ptr<Slot[]> ranks;
    Key other[limit];
    unsigned count = 0, lower = 0;
    Slot begin = width, end = 0, distinct = 0;
    bool fits = true;
    {
        py::gil_scoped_release release;
        ranks.reset(new Slot[width]());
        for (Slot i = 0; i < n; ++i) {
            // Unsigned subtraction maps a key below first past the
            // window because its upper endpoint never wraps.
            const Key key = keys[i], offset = key - first;
            if (offset < width) {
                ranks[offset] = 1;
                begin = std::min(begin, Slot(offset));
                end = std::max(end, Slot(offset + 1));
            } else if (std::find(other, other + count, key) == other + count) {
                if (count == limit) {
                    fits = false;
                    break;
                }
                other[count++] = key;
                lower += key < first;
            }
        }
        if (fits) {
            std::sort(other, other + count);
            distinct = lower;
            for (Slot i = begin; i < end; ++i)
                if (ranks[i]) ranks[i] = ++distinct;
            // At most 2^25 positions plus 32 overflow labels fit in an Id.
            distinct += count - lower;
        }
    }
    if (!fits) return py::none();
    py::array_t<T> labels(distinct);
    py::array_t<Id> a(size), b(size);
    auto* names = labels.mutable_data();
    auto* from = a.mutable_data();
    auto* to = b.mutable_data();
    {
        py::gil_scoped_release release;
        auto save = [&](Slot id, Key key) {
            const Key raw = key ^ high;
            std::memcpy(names + id, &raw, sizeof(T));
        };
        for (unsigned k = 0; k < count; ++k)
            save(k < lower ? k : distinct - count + k, other[k]);
        for (Slot k = begin; k < end; ++k)
            if (ranks[k]) save(ranks[k] - 1, first + k);
        auto id = [&](Key key) -> Id {
            const Key offset = key - first;
            if (offset < width) return ranks[offset] - 1;
            const Slot k = std::lower_bound(other, other + count, key) - other;
            return k < lower ? k : distinct - count + k;
        };
        for (Slot k = 0; k < size; ++k) {
            from[k] = id(keys[k]);
            to[k] = id(keys[size + k]);
        }
    }
    return py::make_tuple(a, b, labels);
}

template <class T>
py::object relabel(const py::array& left, const py::array& right) {
    using Key = typename std::make_unsigned<T>::type;
    const auto size = static_cast<Slot>(left.size());
    const auto n = 2 * size;
    const auto high = std::is_signed<T>::value ? Key(1) << (sizeof(T) * 8 - 1) : Key(0);
    // 2,048 bins fit in L1. Six stable passes at most for 64-bit IDs.
    constexpr unsigned Bits = 11;
    constexpr unsigned buckets = 1u << Bits;
    constexpr unsigned mask = buckets - 1;
    std::unique_ptr<Key[]> keys;
    std::unique_ptr<Slot[]> order;
    const char* x = static_cast<const char*>(left.data());
    const char* y = static_cast<const char*>(right.data());
    const auto sx = left.strides(0), sy = right.strides(0);
    Slot distinct = 1;
    Key changed = 0;
    {
        py::gil_scoped_release release;
        keys.reset(new Key[n]);
        // Copy once. Offsets for the two columns are independent. Do not
        // narrow IDs, assume alignment or keep reading a mutable buffer.
        for (Slot k = 0; k < size; ++k) {
            Key a, b;
            std::memcpy(&a, x + static_cast<py::ssize_t>(k) * sx, sizeof(T));
            std::memcpy(&b, y + static_cast<py::ssize_t>(k) * sy, sizeof(T));
            keys[k] = a ^ high;
            keys[size + k] = b ^ high;
            changed |= (keys[0] ^ keys[k]) | (a ^ b);
        }
    }
    if (changed) {
        auto packed = window<T>(keys.get(), size, high);
        if (!packed.is_none()) return packed;
    }
    {
        py::gil_scoped_release release;
        order.reset(new Slot[n]);
        for (Slot k = 0; k < n; ++k) order[k] = k;
        if (changed) {
            std::unique_ptr<Key[]> target;
            std::unique_ptr<Slot[]> pos;
            for (unsigned shift = 0; shift < sizeof(Key) * 8; shift += Bits) {
                if (!(changed >> shift)) break;
                if (!((changed >> shift) & mask)) continue;
                // The lower digits are already ordered. Sorted runs or
                // a few extreme IDs can leave every higher digit in place.
                Slot sorted = 1;
                while (sorted < n && (keys[sorted - 1] >> shift) <= (keys[sorted] >> shift))
                    ++sorted;
                if (sorted == n) break;
                if (!target) {
                    target.reset(new Key[n]);
                    pos.reset(new Slot[n]);
                }
                Slot counts[buckets] = {};
                for (Slot i = 0; i < n; ++i) ++counts[(keys[i] >> shift) & mask];
                Slot sum = 0;
                for (auto& part : counts) {
                    const Slot length = part;
                    part = sum;
                    sum += length;
                }
                for (Slot i = 0; i < n; ++i) {
                    const auto j = counts[(keys[i] >> shift) & mask]++;
                    target[j] = keys[i];
                    pos[j] = order[i];
                }
                keys.swap(target);
                order.swap(pos);
            }
            for (Slot i = 1; i < n; ++i) distinct += keys[i] != keys[i - 1];
        }
    }
    if (distinct > Slot(std::numeric_limits<Id>::max()))
        throw py::value_error("Too many unique endpoints");
    py::array_t<T> labels(distinct);
    py::array_t<Id> a(size), b(size);
    auto* names = labels.mutable_data();
    auto* from = a.mutable_data();
    auto* to = b.mutable_data();
    {
        py::gil_scoped_release release;
        Id value = -1;
        for (Slot i = 0; i < n; ++i) {
            if (!i || keys[i] != keys[i - 1]) {
                Key base = keys[i] ^ high;
                std::memcpy(names + (++value), &base, sizeof(T));
            }
            const auto j = order[i];
            if (j < size) from[j] = value;
            else to[j - size] = value;
        }
    }
    return py::make_tuple(a, b, labels);
}

inline py::object columns(const py::array& x, const py::array& y) {
    if (x.ndim() != 1 || y.ndim() != 1 || x.size() != y.size() || !x.size() ||
        x.size() > std::numeric_limits<Id>::max() || !x.dtype().is(y.dtype()))
        return py::none();
    const auto kind = x.dtype().kind();
    if ((kind != 'i' && kind != 'u') || !py::cast<bool>(x.dtype().attr("isnative")))
        return py::none();
    if (x.itemsize() == 8)
        return kind == 'i' ? relabel<std::int64_t>(x, y) : relabel<std::uint64_t>(x, y);
    if (x.itemsize() == 4)
        return kind == 'i' ? relabel<Id>(x, y) : relabel<Slot>(x, y);
    return py::none();
}
}  // namespace easygraph_labels
