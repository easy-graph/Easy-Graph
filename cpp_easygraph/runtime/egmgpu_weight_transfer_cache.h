#pragma once
#include "egmgpu_weight_column.h"
#include "egmgpu_wire_encoding.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace easygraph { namespace egmgpu {

// Pageable FP64 fallback for a byte column. A separate scatter needs
// just the base, while a complete reload includes every replacement.
template<class Consumer>
void visit_byte_weight_chunks(const WeightColumn& column, bool base_only, Consumer consume) {
    const auto chunk = std::min<std::size_t>(column.size(), 1U << 17);
    std::unique_ptr<double[]> block(new double[chunk]);
    for (std::size_t i = 0; i < column.size(); i += chunk) {
        const auto count = std::min(chunk, column.size() - i);
        if (base_only) std::copy_n(column.byte_base() + i, count, block.get());
        else column.copy_range(i, count, block.get());
        consume(i, block.get(), count);
    }
}

// Fixed metadata. Each device worker owns one cache and can use one pointer
// at a time. Only the packed bytes are retained. A weak reference lets the
// owning host graph and all its allocation payloads expire independently.
class WeightTransferCache {
    struct Entry {
        std::weak_ptr<const void> owner;
        std::uint64_t identity = 0, revision = 0;
        std::size_t length = 0, payload = 0;
        int origin = -1;
        bool too_large = false;
        std::unique_ptr<eg_transfer::Byte[]> bytes;
        bool refused = false;
    };
    // MRU first. The admission set includes first sightings and refusals.
    std::array<Entry,32> items_{};
    std::size_t used_ = 0, budget_ = 0;
    void forget(Entry& item) {
        if (item.bytes) used_ -= item.payload;
        item = Entry{};
    }

public:
    enum class Status { Skip, First, Invalid, NoSpace, Encoded, Hit };
    struct Result {
        Status status;
        const eg_transfer::Byte* data;
        std::size_t bytes;
        int origin;
    };
    void reset(std::size_t bytes) {
        for (auto& item: items_) forget(item);
        budget_ = bytes;
    }
    void purge() {
        for (auto& item: items_) if (item.identity && item.owner.expired()) forget(item);
    }
    std::size_t budget() const {return budget_;}
    std::size_t used() const {return used_;}

    // A column's immutable base is shared across sparse versions. The
    // caller still restores *all* overlay values in a private GPU buffer.
    // A cold, oversized or non-integral base keeps the original transfer.
    Result lookup(const WeightColumn& column) {
        const auto count = column.size();
        if (!count || count/2 + count%2 > budget_) return {Status::Skip, nullptr, 0, -1};
        const auto id = column.base_id();
        const auto generation = column.base_revision();
        purge();
        std::size_t pos = items_.size(), empty = items_.size();
        for(std::size_t i=0; i<items_.size(); ++i) {
            auto& item = items_[i];
            if (item.identity == id) {
                if (item.revision == generation && item.length == count) {
                    pos=i;
                    break;
                }
                forget(item);
            }
            if (!item.identity && empty==items_.size()) empty = i;
        }
        const bool cold = pos == items_.size();
        if (cold) {
            pos = std::min(items_.size()-1, empty);
            auto& item=items_[pos];
            forget(item);
            item.owner = column.base_lifetime();
            item.identity = id;
            item.revision = generation;
            item.length = count;
        }
        for(;pos;--pos) std::swap(items_[pos],items_[pos-1]);
        auto& item = items_[0];
        if (cold) return {Status::First, nullptr, 0, -1};
        if (item.bytes) return {Status::Hit, item.bytes.get(), item.payload, item.origin};
        if (item.refused) return {Status::Invalid, nullptr, 0, -1};
        if (item.too_large) return {Status::Skip, nullptr, 0, -1};
        const auto encode = eg_transfer::fastest();
        const auto* bytes = column.byte_base();
        auto store = [&](const double* values) -> Result {
            int start = eg_transfer::origin(values, count, encode, false, bytes);
            while (start >= -1) {
                const std::size_t payload = start < 0 ? count : count/2 + count%2;
                if (payload > budget_) {
                    item.too_large = true;
                    return {Status::Skip, nullptr, 0, -1};
                }
                for (std::size_t i = items_.size(); i > 1 && used_ > budget_-payload; --i)
                    if (items_[i-1].bytes) forget(items_[i-1]);
                std::unique_ptr<eg_transfer::Byte[]> encoded(
                    new(std::nothrow) eg_transfer::Byte[payload]);
                if (!encoded) return {Status::NoSpace, nullptr, 0, -1};
                if (start < 0) {
                    if (bytes) std::memcpy(encoded.get(), bytes, count);
                    else if (!encode(values, count, encoded.get())) break;
                } else {
                    auto status = eg_transfer::pairs(values, count, encoded.get(), start, encode, bytes);
                    // Retry before a wider page would displace another live column.
                    if (status == eg_transfer::Packing::Wider && count > budget_ - used_) {
                        start = eg_transfer::origin(values, count, encode, true, bytes);
                        if (start == -2) break;
                        if (start >= 0)
                            status = eg_transfer::pairs(values, count, encoded.get(), start, encode, bytes);
                    }
                    if (status == eg_transfer::Packing::Inexact) break;
                    if (status == eg_transfer::Packing::Wider) {
                        start = -1;
                        continue;
                    }
                }
                item.bytes = std::move(encoded);
                item.payload = payload;
                item.origin = start;
                used_ += payload;
                return {Status::Encoded, item.bytes.get(), payload, start};
            }
            item.refused = true;
            return {Status::Invalid, nullptr, 0, -1};
        };
        if (bytes) return store(nullptr);
        if (!column.sparse()) return store(column.data());
        Result result{Status::Skip, nullptr, 0, -1};
        column.restore_overlay([&](const double* base, const std::vector<int>&,
                                   const std::vector<double>&) {
            result = store(base);
            return true;
        });
        return result;
    }
};
}} // namespace easygraph::egmgpu
