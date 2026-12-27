#pragma once

#include "egmgpu_sha256.h"
#include "egmgpu_weight_column.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace easygraph { namespace egmgpu {

// An immutable source is kept alive until every batch finishes. Different
// workers write disjoint complete leaves. The root always covers the original
// order, byte length, and encoding, regardless of thread count.
template<class T, std::size_t BlockBytes>
class PageRankColumnDigest {
    friend class WeightBlockIndex;
    using Leaf = std::array<unsigned char, 32>;
    static_assert(sizeof(Leaf) == 32, "Digest must have no padding");
    static constexpr std::size_t per_batch() { return (4U << 20) / BlockBytes; }
    static_assert(BlockBytes > 0 && BlockBytes <= (4U << 20), "Invalid block size");
    ImmutableHostArray<T> column_;
    std::vector<Leaf> leaves_;
    std::vector<unsigned char> completed_;

    static std::size_t groups(std::size_t n, std::size_t width) {
        return n / width + (n % width != 0);
    }
    void check_complete() const {
        if (leaves_.size() != groups(column_.payload_bytes(), BlockBytes) ||
            completed_.size() != groups(leaves_.size(), per_batch()) ||
            std::find(completed_.begin(), completed_.end(), 0) != completed_.end())
            throw std::logic_error("Incomplete PageRank column digest");
    }

public:
    explicit PageRankColumnDigest(const ImmutableHostArray<T>& column)
        : column_(column), leaves_(groups(column_.payload_bytes(), BlockBytes)),
          completed_(groups(leaves_.size(), per_batch()), 0) {}
    std::size_t batches() const { return completed_.size(); }
    void scan(std::size_t batch) {
        if (batch >= batches()) throw std::out_of_range("Invalid PageRank digest batch");
        const auto* data = reinterpret_cast<const unsigned char*>(column_.data());
        const auto begin = batch * per_batch();
        const auto end = std::min(begin + per_batch(), leaves_.size());
        for (auto i = begin; i < end; ++i) {
            const auto offset = i * BlockBytes;
            Sha256 hash;
            const std::size_t remaining = column_.payload_bytes() - offset;
            hash.update(data + offset, std::min(BlockBytes, remaining));
            leaves_[i] = hash.final_bytes();
        }
        completed_[batch] = 1;
    }
    // The worker receives a read-only view and disjoint storage for
    // complete leaves. Fall back to the same CPU implementation on a
    // resource refusal. No GPU-specific keys or padding reach the catalog.
    template<class Worker>
    bool scan_pages(Worker&& worker) {
        static_assert(BlockBytes == 4096, "Expected SHA-256 page layout");
        const auto bytes = column_.payload_bytes(), count = bytes / BlockBytes;
        if (!count || !worker(column_.data(), count, leaves_.data())) return false;
        if (const auto rest = bytes % BlockBytes) {
            Sha256 hash;
            const auto* data = reinterpret_cast<const unsigned char*>(column_.data());
            hash.update(data + count * BlockBytes, rest);
            leaves_[count] = hash.final_bytes();
        }
        std::fill(completed_.begin(), completed_.end(), 1);
        return true;
    }
    template<class Worker>
    void scan_or_fallback(Worker&& worker) {
        if (!scan_pages(worker)) {
            for (std::size_t i = 0; i < batches(); ++i) scan(i);
        }
    }
    static std::string root(const std::vector<Leaf>& leaves, std::uint64_t bytes,
                            const std::string& tag) {
        Sha256 hash;
        hash.update(reinterpret_cast<const unsigned char*>(tag.data()), tag.size());
        unsigned char length[8];
        for (int i = 0; i < 8; ++i) length[i] = static_cast<unsigned char>(bytes >> (8*i));
        hash.update(length, sizeof(length));
        hash.update(reinterpret_cast<const unsigned char*>(leaves.data()), leaves.size() * sizeof(Leaf));
        return hash.final_hex();
    }
    std::string index_root() const {
        static_assert(sizeof(T) == 4 && BlockBytes == 4096, "Expected incoming int32 indices");
        check_complete();
        return root(leaves_, column_.payload_bytes(), "EGGPU-PR-indices-i32-4096-v1");
    }
};

using IncomingIndexDigest = PageRankColumnDigest<int, 4096>;
using IncomingWeightDigest = PageRankColumnDigest<double, 4096>;

// An internal identity for a derived FP64 PageRank column. Each leaf is
// SHA256(4 KiB of incoming weights), with an unpadded last extent. The root
// binds format, length and all *ordered* leaf digests. Public manifests and
// original outgoing columns continue to use SHA256 of the entire byte array.
// Only an exact, already verified native packet may supply touched positions.
class WeightBlockIndex {
    using Leaf = std::array<unsigned char, 32>;
    using Leaves = std::vector<Leaf>;
    static constexpr std::size_t block_bytes() { return 4096; }
    static_assert(sizeof(Leaf) == 32, "Digest must have no padding");
    std::shared_ptr<const Leaves> leaves_;
    std::uint64_t size_ = 0;
    std::uint64_t scanned_ = 0;
    std::string anchor_;
    std::uint64_t anchor_id_ = 0, anchor_revision_ = 0, encoded_ = 0;
    bool overlay_ = false;

    static std::string root(const Leaves& leaves, std::uint64_t bytes) {
        return IncomingWeightDigest::root(leaves, bytes, "EGGPU-PR-weights-f64-4096-v1");
    }

    static Leaf digest(const unsigned char* values, std::size_t bytes,
                       std::size_t leaf, std::uint64_t& scanned) {
        const std::size_t offset = leaf * block_bytes();
        const auto length = std::min(block_bytes(), bytes - offset);
        Sha256 hash;
        hash.update(values + offset, length);
        scanned += length;
        return hash.final_bytes();
    }

    static Leaf refresh_leaf(const ImmutableHostArray<double>& weights, std::size_t i,
                             std::uint64_t& scanned) {
        return digest(reinterpret_cast<const unsigned char*>(weights.data()),
                      weights.payload_bytes(), i, scanned);
    }
    static Leaf refresh_leaf(const WeightColumn& weights, std::size_t i,
                             std::uint64_t& scanned) {
        if (!weights.sparse() && !weights.packed()) return refresh_leaf(weights.dense(), i, scanned);
        constexpr auto width = block_bytes() / sizeof(double);
        std::array<double, width> block;
        const auto count = std::min(width, weights.size() - width*i);
        weights.copy_range(width*i, count, block.data());
        return digest(reinterpret_cast<const unsigned char*>(block.data()),
                      count*sizeof(double), 0, scanned);
    }

public:
    bool enabled() const { return static_cast<bool>(leaves_); }
    std::uint64_t scanned() const { return scanned_; }
    std::uint64_t resident() const {
        return leaves_ ? leaves_->size() * sizeof(Leaf) : 0;
    }
    std::uint64_t encoded() const { return encoded_; }
    void mark_reuse() { scanned_ = encoded_ = 0; }

    std::string build(const ImmutableHostArray<double>& weights) {
        IncomingWeightDigest digest(weights);
        for (std::size_t i = 0; i < digest.batches(); ++i) digest.scan(i);
        return finish(std::move(digest));
    }

    std::string finish(IncomingWeightDigest&& digest) {
        digest.check_complete();
        const auto& weights = digest.column_;
        const auto size = weights.payload_bytes();
        const std::string key = root(digest.leaves_, size);
        leaves_ = std::make_shared<Leaves>(std::move(digest.leaves_));
        scanned_ = size;
        size_ = size;
        anchor_ = key;
        anchor_id_ = weights.storage_id();
        anchor_revision_ = weights.revision();
        overlay_ = false;
        encoded_ = 0;
        return key;
    }

    template<class Column>
    std::string refresh(const Column& weights,
                        const std::vector<int>& positions) {
        if (!leaves_ || weights.payload_bytes() != size_)
            throw std::invalid_argument("PageRank patch and block index have different geometry");
        // On an encoding switch or materialization the latest packet
        // alone cannot enumerate all edits since the dense anchor.
        std::vector<unsigned char> dirty(leaves_->size(), overlay_ ? 1 : 0);
        for (const int position : positions) {
            if (position < 0 || static_cast<std::size_t>(position) >= weights.size())
                throw std::invalid_argument("PageRank weight patch lies outside block index");
            dirty[static_cast<std::size_t>(position) / (block_bytes() / sizeof(double))] = 1;
        }
        if (positions.empty() && !overlay_) {
            mark_reuse();
            return root(*leaves_, size_);
        }
        auto next = std::make_shared<Leaves>(*leaves_);
        std::uint64_t scanned = 0;
        for (std::size_t i = 0; i < dirty.size(); ++i) {
            if (dirty[i]) (*next)[i] = refresh_leaf(weights, i, scanned);
        }
        const std::string key = root(*next, size_);
        anchor_.clear();
        overlay_ = false;
        encoded_ = 0;
        leaves_ = std::move(next);
        scanned_ = scanned;
        return key;
    }

    // In overlay mode the ordered leaf list still describes the last
    // *dense* column. Only a column backed by that exact immutable allocation
    // and revision may use its digest as the anchor. Older branches retain
    // their own leaf lists and anchor. The packet has already been validated.
    std::string refresh_committed(const WeightColumn& weights,
                                  const std::vector<int>& positions,
                                  bool prefer_overlay) {
        if (!leaves_ || weights.payload_bytes() != size_)
            throw std::invalid_argument("PageRank patch and block index have different geometry");
        if (prefer_overlay && !anchor_.empty() &&
            weights.base_id() == anchor_id_ && weights.base_revision() == anchor_revision_) {
            for (int p : positions)
                if (p < 0 || static_cast<std::size_t>(p) >= weights.size())
                    throw std::invalid_argument("PageRank weight patch lies outside block index");
            mark_reuse();
            if (weights.sparse()) {
                auto key = weights.overlay_identity<Sha256>(anchor_, encoded_);
                overlay_ = true;
                return key;
            }
            // Every entry was restored bit-for-bit.
            overlay_ = false;
            return anchor_;
        }
        auto key = refresh(weights, positions);
        if (!weights.sparse()) {
            anchor_ = key;
            anchor_id_ = weights.base_id();
            anchor_revision_ = weights.base_revision();
        }
        return key;
    }
};

}}  // namespace easygraph::egmgpu
