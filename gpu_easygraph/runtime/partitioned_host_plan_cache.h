#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gpu_easygraph {
namespace runtime {

enum class PartitionedHostPlanAlgorithm {
    Bfs,
    Wcc,
    Sssp,
    Ego,
};

const char* partitioned_host_plan_algorithm_name(
    PartitionedHostPlanAlgorithm algorithm);

// This key identifies immutable host-side execution metadata derived from a
// validated partition manifest.  The device group is canonicalized for cache
// identity only; callers retain their requested order for execution and
// result diagnostics.
struct PartitionedHostPlanCacheKey {
    PartitionedHostPlanAlgorithm algorithm;
    std::string graph_id;
    std::uint64_t generation;
    std::string view_signature;
    std::string topology_signature;
    bool weighted;
    std::string weight_signature;
    std::uint64_t vertex_count;
    std::uint64_t adjacency_count;
    std::vector<int> device_group;
    // Host representation choice; independent of the validated graph identity.
    std::string plan_variant;

    bool operator==(const PartitionedHostPlanCacheKey& other) const;
};

struct PartitionedHostPlanCacheKeyHash {
    std::size_t operator()(const PartitionedHostPlanCacheKey& key) const;
};

// Constructs a fail-closed key from a validated native graph identity.  All
// manifest signatures are required to be canonical lower-case SHA-256 values;
// weighted and unweighted views have distinct weight-signature rules.
PartitionedHostPlanCacheKey make_partitioned_host_plan_cache_key(
    PartitionedHostPlanAlgorithm algorithm,
    const std::string& graph_id,
    std::uint64_t generation,
    const std::string& view_signature,
    const std::string& topology_signature,
    bool weighted,
    const std::string& weight_signature,
    std::uint64_t vertex_count,
    std::uint64_t adjacency_count,
    const std::vector<int>& requested_device_group,
    const std::string& plan_variant = std::string());

struct PartitionedHostPlanCacheStats {
    std::uint64_t hits;
    std::uint64_t builders;
    std::uint64_t waiters;
    std::uint64_t build_failures;
    std::uint64_t evictions;
    std::uint64_t generation_invalidations;
    std::size_t entries;
    std::size_t capacity;

    PartitionedHostPlanCacheStats()
        : hits(0),
          builders(0),
          waiters(0),
          build_failures(0),
          evictions(0),
          generation_invalidations(0),
          entries(0),
          capacity(0) {}
};

template <typename Plan>
class PartitionedHostPlanCache {
public:
    typedef std::shared_ptr<const Plan> PlanPtr;

    struct AcquireResult {
        PlanPtr plan;
        bool cache_hit;
        bool builder;
        bool waiter;
        bool build_seconds_measured;
        double build_seconds;
        std::size_t entry_count;

        AcquireResult()
            : cache_hit(false),
              builder(false),
              waiter(false),
              build_seconds_measured(false),
              build_seconds(0.0),
              entry_count(0) {}
    };

    explicit PartitionedHostPlanCache(std::size_t capacity)
        : capacity_(capacity), next_token_(1) {
        if (capacity_ == 0) {
            throw std::invalid_argument(
                "partitioned host-plan cache capacity must be positive");
        }
        stats_.capacity = capacity_;
    }

    template <typename Builder>
    AcquireResult acquire(
        const PartitionedHostPlanCacheKey& key, Builder builder) {
        typedef std::promise<PlanPtr> Promise;
        typedef std::shared_future<PlanPtr> Future;

        AcquireResult result;
        Future future;
        std::unique_ptr<Promise> promise;
        std::uint64_t token = 0;

        {
            std::lock_guard<std::mutex> guard(mutex_);
            typename EntryMap::iterator found = entries_.find(key);
            if (found != entries_.end()) {
                if (!found->second.building) {
                    touch_locked(found);
                    result.cache_hit = true;
                    result.plan = found->second.future.get();
                    result.entry_count = lru_.size();
                    ++stats_.hits;
                    return result;
                }
                future = found->second.future;
                result.waiter = true;
                ++stats_.waiters;
            } else {
                // Coalesce even an older immutable snapshot while it builds.
                // Only completed, current plans occupy slots in the LRU.
                promise.reset(new Promise());
                token = next_token_++;
                Entry entry;
                entry.future = promise->get_future().share();
                entry.token = token;
                entry.latest_generation = observe_generation_locked(key);
                entry.retired = key.generation < entry.latest_generation;
                entry.lru = lru_.end();
                entries_.emplace(key, entry);
                result.builder = true;
                ++stats_.builders;
            }
        }

        if (result.waiter) {
            result.plan = future.get();
            std::lock_guard<std::mutex> guard(mutex_);
            result.entry_count = lru_.size();
            return result;
        }

        const std::chrono::steady_clock::time_point build_begin =
            std::chrono::steady_clock::now();
        try {
            result.plan = builder();
            if (!result.plan) {
                throw std::runtime_error(
                    "partitioned host-plan builder returned a null plan");
            }
            result.build_seconds_measured = true;
            result.build_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - build_begin).count();

            std::lock_guard<std::mutex> guard(mutex_);
            auto found = entries_.find(key);
            if (found != entries_.end() && found->second.token == token) {
                if (found->second.retired) {
                    entries_.erase(found);
                } else {
                    lru_.push_front(key);
                    found->second.lru = lru_.begin();
                    found->second.building = false;
                    prune_locked();
                }
            }
            result.entry_count = lru_.size();
            promise->set_value(result.plan);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            std::lock_guard<std::mutex> guard(mutex_);
            auto found = entries_.find(key);
            if (found != entries_.end() && found->second.token == token)
                erase_locked(found);
            ++stats_.build_failures;
            promise->set_exception(error);
            std::rethrow_exception(error);
        }
        return result;
    }

    // Borrow a completed entry without inserting an index, changing LRU order,
    // or waiting for a builder. The predicate must not re-enter this cache.
    // The caller decides its semantic compatibility and bounds the lease.
    template <typename Predicate>
    PlanPtr find_completed(Predicate predicate) const {
        std::lock_guard<std::mutex> guard(mutex_);
        for (const auto& key : lru_) {
            const auto found = entries_.find(key);
            if (found == entries_.end() || found->second.building) continue;
            const PlanPtr& plan = found->second.future.get();
            if (plan && predicate(key, *plan)) return plan;
        }
        return PlanPtr();
    }

    // Retire one immutable version. Existing PlanPtr readers keep their
    // storage; a future request for another snapshot uses its own key.
    std::size_t forget(const std::string& graph_id, std::uint64_t generation,
                       const std::string& view_signature) {
        std::lock_guard<std::mutex> guard(mutex_);
        std::size_t count = 0;
        for (auto item = entries_.begin(); item != entries_.end();) {
            const auto& key = item->first;
            if (key.graph_id == graph_id && key.generation == generation &&
                key.view_signature == view_signature) {
                auto stale = item++;
                if (stale->second.building) {
                    stale->second.retired = true;
                } else {
                    erase_locked(stale);
                    ++count;
                }
            } else {
                ++item;
            }
        }
        return count;
    }

    // Clearing drops only cache ownership.  Plans already leased by active
    // calls, and futures already observed by waiters, remain valid.
    std::size_t clear() {
        std::lock_guard<std::mutex> guard(mutex_);
        const std::size_t released = lru_.size();
        entries_.clear();
        lru_.clear();
        return released;
    }

    PartitionedHostPlanCacheStats stats() const {
        std::lock_guard<std::mutex> guard(mutex_);
        PartitionedHostPlanCacheStats result = stats_;
        result.entries = lru_.size();
        result.capacity = capacity_;
        return result;
    }

private:
    struct Entry {
        std::shared_future<PlanPtr> future;
        bool building = true;
        bool retired = false;
        std::uint64_t latest_generation = 0;
        std::uint64_t token = 0;
        typename std::list<PartitionedHostPlanCacheKey>::iterator lru;
    };

    typedef std::unordered_map<
        PartitionedHostPlanCacheKey,
        Entry,
        PartitionedHostPlanCacheKeyHash> EntryMap;

    void touch_locked(typename EntryMap::iterator entry) {
        lru_.splice(lru_.begin(), lru_, entry->second.lru);
        entry->second.lru = lru_.begin();
    }

    void erase_locked(typename EntryMap::iterator entry) {
        if (!entry->second.building) lru_.erase(entry->second.lru);
        entries_.erase(entry);
    }

    // A retired builder must remember newer generations even if their plans
    // are forgotten first. The last entry takes this history with it.
    std::uint64_t observe_generation_locked(
        const PartitionedHostPlanCacheKey& key) {
        (void)partitioned_host_plan_algorithm_name(key.algorithm);
        auto latest = key.generation;
        for (auto item = entries_.begin(); item != entries_.end();) {
            auto current = item++;
            if (current->first.algorithm != key.algorithm ||
                current->first.graph_id != key.graph_id) continue;
            auto& entry = current->second;
            latest = std::max(latest, entry.latest_generation);
            entry.latest_generation = latest;
            if (current->first.generation < key.generation && !entry.retired) {
                if (entry.building) entry.retired = true;
                else erase_locked(current);
                ++stats_.generation_invalidations;
            }
        }
        return latest;
    }

    void prune_locked() {
        while (lru_.size() > capacity_) {
            typename EntryMap::iterator victim = entries_.find(lru_.back());
            if (victim == entries_.end()) {
                throw std::logic_error(
                    "partitioned host-plan cache LRU is inconsistent");
            }
            erase_locked(victim);
            ++stats_.evictions;
        }
    }

    const std::size_t capacity_;
    mutable std::mutex mutex_;
    EntryMap entries_;
    std::list<PartitionedHostPlanCacheKey> lru_;
    std::uint64_t next_token_;
    PartitionedHostPlanCacheStats stats_;
};

}  // namespace runtime
}  // namespace gpu_easygraph
