#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gpu_easygraph { namespace runtime {

// A host plan can predate runtime startup and survive a restart. Keep only
// weak links to runtime caches, never to a worker or a CUDA context.
struct ResidentResources {
    std::mutex mutex;
    std::map<std::string, std::shared_ptr<void> > entries;

private:
    struct Registry {
        std::mutex mutex;
        std::vector<std::weak_ptr<ResidentResources> > caches;
    };
    static std::shared_ptr<Registry> registry() {
        static auto value = std::make_shared<Registry>();
        return value;
    }

    void release(const std::string& prefix) {
        for (;;) {
            // Drop the cache reference outside the lock. In-flight callers
            // retain their own shared_ptr until their last transfer finishes.
            std::shared_ptr<void> released;
            std::lock_guard<std::mutex> lock(mutex);
            auto it = entries.lower_bound(prefix);
            if (it == entries.end() || it->first.compare(0, prefix.size(), prefix))
                return;
            released.swap(it->second);
            entries.erase(it);
        }
    }

public:
    static std::shared_ptr<ResidentResources> create() {
        auto cache = std::make_shared<ResidentResources>();
        auto active = registry();
        std::lock_guard<std::mutex> lock(active->mutex);
        for (auto& slot : active->caches) {
            if (slot.expired()) {
                slot = cache;
                return cache;
            }
        }
        active->caches.push_back(cache);
        return cache;
    }

    struct Owner {
        explicit Owner(const std::string& prefix) : prefix_(prefix), active_(registry()) {}
        ~Owner() {
            for (std::size_t i = 0; ; ++i) {
                std::shared_ptr<ResidentResources> cache;
                {
                    std::lock_guard<std::mutex> lock(active_->mutex);
                    if (i == active_->caches.size()) return;
                    cache = active_->caches[i].lock();
                }
                if (cache) cache->release(prefix_);
            }
        }
        Owner(const Owner&) = delete;
        Owner& operator=(const Owner&) = delete;

    private:
        std::string prefix_;
        std::shared_ptr<Registry> active_;
    };
};

} }  // namespace gpu_easygraph::runtime
