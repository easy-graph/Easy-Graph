#pragma once
#include "immutable_host_array.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace easygraph { namespace egmgpu {

// FP64 columns shared by committed CSR, SSSP plans and PageRank transposes.
// Keep one immutable base and at most one sorted overlay, independent of the
// number of commits. This lets a retained reader keep its exact old column.
class WeightColumn {
    struct Delta {
        const std::uint64_t id = next_host_array_identity();
        std::vector<int> slots;
        std::vector<double> values;
    };
    ImmutableHostArray<double> base_;
    std::shared_ptr<const Delta> changes_;
    // Byte-valued input has an exact binary64 representation. Retain a
    // private copy, never a pointer into a caller's mutable array. Readers
    // that actually need a contiguous double* share a single lazy expansion.
    struct ByteBase {
        const ImmutableHostArray<std::uint8_t> values;
        mutable std::once_flag expand;
        mutable ImmutableHostArray<double> flat;
        mutable std::atomic<std::size_t> extra{0};
        explicit ByteBase(std::vector<std::uint8_t> data) : values(std::move(data)) {}
        const ImmutableHostArray<double>& expanded() const {
            std::call_once(expand, [this] {
                flat = std::vector<double>(values.begin(), values.end());
                extra.store(flat.capacity() * sizeof(double), std::memory_order_release);
            });
            return flat;
        }
    };
    std::shared_ptr<const ByteBase> packed_;
    const ImmutableHostArray<double>& dense_base() const {
        return packed_ ? packed_->expanded() : base_;
    }
    bool same_base(const WeightColumn& rhs) const {
        if (packed_ || rhs.packed_) return packed_ == rhs.packed_;
        return base_.shares_with(rhs.base_);
    }
    const double& base_value(std::size_t slot) const {
        if (!packed_) return base_[slot];
        // Preserve reference semantics without unpacking the entire base.
        // This inline accessor is shared by C++11 and newer CUDA host
        // translation units. Require constant initialization in every TU.
        // A lambda-built static can emit a runtime store to a coalesced
        // read-only table when the language modes differ.
        static constexpr double values[256] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
            32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
            48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
            64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
            80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
            96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
            112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
            128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
            144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
            160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175,
            176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
            192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
            208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
            224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
            240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
        };
        return values[packed_->values[slot]];
    }
    std::vector<double> copy_base() const {
        if (!packed_) return base_.view();
        const auto& a = packed_->values;
        return std::vector<double>(a.begin(), a.end());
    }
    template<class T>
    double sum_from(const T* raw, std::size_t begin, std::size_t end) const {
        double sum = 0.0;
        if (changes_) {
            for (auto i = first_at(begin); i < changes_->slots.size(); ++i) {
                const auto slot = static_cast<std::size_t>(changes_->slots[i]);
                if (slot >= end) break;
                while (begin < slot) sum += raw[begin++];
                sum += changes_->values[i];
                begin = slot + 1;
            }
        }
        while (begin < end) sum += raw[begin++];
        return sum;
    }


    std::size_t first_at(std::size_t slot) const {
        const auto& slots = changes_->slots;
        return static_cast<std::size_t>(
            std::lower_bound(slots.begin(), slots.end(), static_cast<int>(slot)) - slots.begin());
    }
    static void check_slot(int slot, std::size_t n) {
        if (slot < 0 || static_cast<std::size_t>(slot) >= n)
            throw std::invalid_argument("Weight slot out of bounds");
    }

public:
    WeightColumn() = default;
    explicit WeightColumn(std::vector<double> input) : base_(std::move(input)) {}
    WeightColumn& operator=(std::vector<double> input) {
        base_ = std::move(input);
        packed_.reset();
        changes_.reset();
        return *this;
    }
    static WeightColumn from_bytes(std::vector<std::uint8_t> data) {
        WeightColumn result;
        if (!data.empty()) result.packed_ = std::make_shared<ByteBase>(std::move(data));
        return result;
    }
    bool packed() const { return static_cast<bool>(packed_); }
    bool empty() const { return size() == 0; }
    std::size_t size() const { return packed_ ? packed_->values.size() : base_.size(); }
    std::uint64_t payload_bytes() const { return size() * sizeof(double); }
    bool sparse() const { return static_cast<bool>(changes_); }
    std::uint64_t overlay_bytes() const {
        return changes_ ? changes_->slots.size() * (sizeof(int) + sizeof(double)) : 0;
    }
    // The host base alone is not the committed column. Consumers that can
    // restore the whole delta atomically in a private buffer may use both.
    template<class Consumer>
    bool restore_overlay(Consumer consume) const {
        return changes_ && consume(dense_base().data(), changes_->slots, changes_->values);
    }
    // A byte view describes the immutable base, never its replacements.
    // Uploaders must apply the complete overlay before publishing a view.
    const std::uint8_t* byte_base() const {
        return packed_ ? packed_->values.data() : nullptr;
    }
    // Exactly this version, excluding any base with an unapplied overlay.
    const ImmutableHostArray<std::uint8_t>* byte_values() const {
        return packed_ && !changes_ ? &packed_->values : nullptr;
    }
    template<class Consumer>
    bool visit_replacements(Consumer consume) const {
        return changes_ && consume(changes_->slots, changes_->values);
    }
    const ImmutableHostArray<double>& dense() const {
        if (changes_) throw std::logic_error("Sparse weights require materialization");
        return dense_base();
    }
    const std::vector<double>& view() const { return dense().view(); }
    const double* data() const { return dense().data(); }
    std::uint64_t storage_id() const { return sparse() ? changes_->id : base_id(); }
    std::uint64_t base_id() const { return packed_ ? packed_->values.storage_id() : base_.storage_id(); }
    std::weak_ptr<const void> base_lifetime() const {return packed_ ? packed_->values.lifetime() : base_.lifetime();}
    std::uint64_t base_revision() const {return packed_ ? packed_->values.revision() : base_.revision();}
    long owners() const { return sparse() ? changes_.use_count() : (packed_ ? packed_.use_count() : base_.owners()); }
    bool shares_with(const WeightColumn& other) const {
        return changes_ == other.changes_ && same_base(other);
    }
    WeightColumn deep_clone() const { return WeightColumn(materialize()); }
    std::uint64_t detach() {
        if (!sparse() && !packed_) return base_.detach();
        *this = materialize();
        return payload_bytes();
    }
    void set(std::size_t i, double value) {
        if (i >= size()) throw std::out_of_range("Invalid weight slot");
        if (sparse() || packed_) detach();
        base_.set(i, value);
    }

    // Callers needing the *flat* SHA-256 must visit every original byte in
    // order. Feed base runs and their replacements to one ordinary digest
    // stream. The extent format and the hash stay identical to a dense CSR.
    template<class Consumer>
    void visit(Consumer consume) const {
        if (packed_) {
            std::array<double, 2048> scratch;
            for (std::size_t j = 0; j < size(); j += scratch.size()) {
                const auto n = std::min(size() - j, scratch.size());
                copy_range(j, n, scratch.data());
                consume(scratch.data(), n);
            }
            return;
        }
        std::size_t begin = 0;
        if (changes_) {
            const auto& slots = changes_->slots;
            for (std::size_t i = 0; i < slots.size();) {
                const std::size_t pos = static_cast<std::size_t>(slots[i]);
                if (pos > begin) consume(base_.data() + begin, pos - begin);
                const std::size_t start = i++;
                while (i < slots.size() && slots[i] == slots[i-1] + 1) ++i;
                consume(changes_->values.data() + start, i - start);
                begin = pos + (i - start);
            }
        }
        if (begin < size()) consume(base_.data() + begin, size() - begin);
    }
    // Optional, domain-separated SHA-256 of a canonical sparse encoding.
    // The absolute replacements are sorted, unique, and never contain a
    // bitwise restoration to the verified base. Hash the complete overlay,
    // not just the latest packet. Commit admission checks little-endian f64.
    template<class Hasher>
    std::string overlay_identity(const std::string& base_sha256,
                                 std::uint64_t& bytes) const {
        if (!changes_ || base_sha256.size() != 64)
            throw std::logic_error("Missing verified base for sparse weight identity");
        static_assert(sizeof(int) == 4 && sizeof(double) == 8, "Expected i32/f64");
        static const unsigned char tag[] = "EGGPU-weights-f64-overlay-v1:";
        // A flat FP64 payload cannot be this byte stream, even if its first
        // values spell the tag. Every field after the tag is 4-byte aligned
        // in length, and the tag's length is not divisible by four.
        static_assert((sizeof(tag) - 1) % 4 != 0, "Separate flat and sparse encodings");
        const std::uint64_t shape[] = {payload_bytes(), changes_->slots.size()};
        Hasher digest;
        digest.update(tag, sizeof(tag) - 1);
        digest.update(reinterpret_cast<const unsigned char*>(base_sha256.data()), 64);
        digest.update(reinterpret_cast<const unsigned char*>(shape), sizeof(shape));
        digest.update(reinterpret_cast<const unsigned char*>(changes_->slots.data()),
                      changes_->slots.size() * sizeof(int));
        digest.update(reinterpret_cast<const unsigned char*>(changes_->values.data()),
                      changes_->values.size() * sizeof(double));
        bytes = sizeof(tag) - 1 + 64 + sizeof(shape) + overlay_bytes();
        return digest.final_hex();
    }

    template<class Hasher>
    std::string sha256() const {
        Hasher digest;
        visit([&](const double* array, std::size_t count) {
            digest.update(reinterpret_cast<const unsigned char*>(array), count * sizeof(double));
        });
        return digest.final_hex();
    }
    std::size_t capacity_bytes() const {
        const auto bytes = packed_ ? packed_->values.capacity() +
            packed_->extra.load(std::memory_order_acquire) : base_.capacity() * sizeof(double);
        return bytes + (changes_
            ? changes_->slots.capacity() * sizeof(int) +
              changes_->values.capacity() * sizeof(double) : 0);
    }

    // A commit needs to know how many new slots it will add. Return
    // membership together with the value to avoid a second binary search.
    const double& lookup(std::size_t pos, bool& replaced) const {
        if (changes_) {
            const auto i = first_at(pos);
            if (i < changes_->slots.size() && static_cast<std::size_t>(changes_->slots[i]) == pos) {
                replaced = true;
                return changes_->values[i];
            }
        }
        replaced = false;
        return base_value(pos);
    }
    const double& operator[](std::size_t pos) const {
        bool replaced;
        return lookup(pos, replaced);
    }
    // Recompute an outgoing row in its original CSR order. An updated
    // high-degree vertex may have millions of neighbors. Find the first
    // replacement once and advance through the sorted slots with the row.
    double sum_range(std::size_t begin, std::size_t end) const {
        if (begin > end || end > size())
            throw std::invalid_argument("Invalid weight sum range");
        if (begin == end) return 0.0;
        return packed_ ? sum_from(packed_->values.data(), begin, end)
                       : sum_from(base_.data(), begin, end);
    }

    // Copy only the dirty digest extent, or reconstruct one contiguous array
    // for a cache miss, upload to a different device or full-copy control.
    void copy_range(std::size_t start, std::size_t length, double* output) const {
        if (start > size() || length > size() - start || (length && !output))
            throw std::invalid_argument("Invalid weight range");
        if (!length) return;
        if (packed_) {
            const auto* raw = packed_->values.data() + start;
            std::copy_n(raw, length, output);
        } else {
            std::memcpy(output, base_.data() + start, length * sizeof(double));
        }
        if (!changes_) return;
        for (auto i = first_at(start); i < changes_->slots.size(); ++i) {
            const auto slot = static_cast<std::size_t>(changes_->slots[i]);
            if (slot >= start + length) break;
            output[slot - start] = changes_->values[i];
        }
    }
    std::vector<double> materialize() const {
        auto result = copy_base();
        if (changes_) {
            for (std::size_t i = 0; i < changes_->slots.size(); ++i)
                result[changes_->slots[i]] = changes_->values[i];
        }
        return result;
    }

    // Compute the exact packet new <- previous. Identical immutable bases
    // permit a merge of two sorted overlay lists, including restorations
    // and signed zero. Different bases require a scan. Stop once the
    // caller's sparse limit is exceeded and a full transfer is cheaper.
    std::size_t differences(const WeightColumn& previous, std::size_t limit,
                            std::vector<int>& slots, std::vector<double>& values) const {
        if (size() != previous.size() || !slots.empty() || !values.empty() ||
            size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Invalid weight difference request");
        if (shares_with(previous)) return 0;
        auto compare = [&](std::size_t i, const double& before, const double& after) {
            if (std::memcmp(&before, &after, sizeof(double)) != 0) {
                slots.push_back(static_cast<int>(i));
                values.push_back(after);
            }
        };
        std::size_t scanned = 0;
        if (same_base(previous)) {
            const Delta* a = previous.changes_.get();
            const Delta* b = changes_.get();
            const std::size_t m = a ? a->slots.size() : 0;
            const std::size_t n = b ? b->slots.size() : 0;
            std::size_t i = 0, j = 0;
            while ((i < m || j < n) && slots.size() <= limit) {
                const int lhs = i < m ? a->slots[i] : std::numeric_limits<int>::max();
                const int rhs = j < n ? b->slots[j] : std::numeric_limits<int>::max();
                const int pos = std::min(lhs, rhs);
                compare(pos, lhs == pos ? a->values[i] : base_value(pos),
                             rhs == pos ? b->values[j] : base_value(pos));
                i += lhs == pos;
                j += rhs == pos;
                ++scanned;
            }
            return scanned;
        }

        // Bounded staging avoids materializing a sparse column just to
        // compare a historical version with a different immutable base.
        const std::size_t chunk = std::min<std::size_t>(size(), 8192U);
        const bool old_scratch = previous.sparse() || previous.packed();
        const bool new_scratch = sparse() || packed_;
        std::vector<double> old_block(old_scratch ? chunk : 0);
        std::vector<double> new_block(new_scratch ? chunk : 0);
        for (std::size_t lo = 0; lo < size() && slots.size() <= limit; lo += chunk) {
            const auto count = std::min(chunk, size() - lo);
            if (old_scratch) previous.copy_range(lo, count, old_block.data());
            if (new_scratch) copy_range(lo, count, new_block.data());
            const auto* before = old_scratch ? old_block.data() : previous.data() + lo;
            const auto* after = new_scratch ? new_block.data() : data() + lo;
            scanned += count;
            if (!std::memcmp(before, after, sizeof(double) * count)) continue;
            for (std::size_t j = 0; j < count && slots.size() <= limit; ++j)
                compare(lo + j, before[j], after[j]);
        }
        return scanned;
    }

    // The packet is ordered by outgoing slot, not by incoming slot. Validate
    // and merge by incoming slot, discarding bitwise restorations to the base.
    // A dense update takes one copy; avoid allocating a second large sort map.
    std::uint64_t apply(const std::vector<int>& slots, const std::vector<double>& values,
                        bool allow_sparse) {
        if (slots.size() != values.size())
            throw std::invalid_argument("Invalid weight packet shape");
        if (slots.empty()) return 0;
        const auto limit = size() / 64U;
        const auto duplicate = "Duplicate weight slot";
        if (!allow_sparse || slots.size() > limit ||
            size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            std::vector<bool> seen(size());
            for (const auto slot : slots) {
                check_slot(slot, size());
                if (seen[slot]) throw std::invalid_argument(duplicate);
                seen[slot] = true;
            }
            auto updated = materialize();
            for (std::size_t i = 0; i < slots.size(); ++i) updated[slots[i]] = values[i];
            *this = std::move(updated);
            return payload_bytes();
        }

        std::vector<std::pair<int, double>> batch;
        batch.reserve(slots.size());
        for (std::size_t i = 0; i < slots.size(); ++i) {
            check_slot(slots[i], size());
            batch.emplace_back(slots[i], values[i]);
        }
        using Update = std::pair<int, double>;
        std::sort(batch.begin(), batch.end(), [](const Update& a, const Update& b) {
            return a.first < b.first;
        });
        auto next = std::make_shared<Delta>();
        const auto count = changes_ ? changes_->slots.size() : 0;
        next->slots.reserve(count + batch.size());
        next->values.reserve(count + batch.size());
        std::size_t i = 0, j = 0;
        while (i < count || j < batch.size()) {
            if (j == batch.size() || (i < count && changes_->slots[i] < batch[j].first)) {
                next->slots.push_back(changes_->slots[i]);
                next->values.push_back(changes_->values[i++]);
                continue;
            }
            const auto& entry = batch[j];
            if (j > 0 && batch[j - 1].first == entry.first)
                throw std::invalid_argument(duplicate);
            if (i < count && changes_->slots[i] == entry.first) ++i;
            if (std::memcmp(&base_value(entry.first), &entry.second, sizeof(double)) != 0) {
                next->slots.push_back(entry.first);
                next->values.push_back(entry.second);
            }
            ++j;
        }
        if (next->slots.size() > limit) {
            auto updated = copy_base();
            for (std::size_t k = 0; k < next->slots.size(); ++k)
                updated[next->slots[k]] = next->values[k];
            *this = std::move(updated);
            return payload_bytes();
        }
        if (next->slots.empty()) changes_.reset();
        else changes_ = std::move(next);
        return 0;
    }
};
}} // namespace easygraph::egmgpu
