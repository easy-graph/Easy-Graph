"""Run the native worker, planning and ownership code without CUDA."""

import os
import shutil
import subprocess
import sys

from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def runtime_check(tmp_path_factory):
    runtime = Path(__file__).resolve().parents[2] / "gpu_easygraph" / "runtime"
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler or not runtime.is_dir() or sys.platform == "win32":
        pytest.skip("requires a source checkout and a Unix C++ compiler")
    tmp = tmp_path_factory.mktemp("cuqueue")
    (tmp / "cuda_runtime_api.h").write_text(_CUDA)
    (tmp / "check.cpp").write_text(_CHECK)
    sources = [
        "device_worker.cpp",
        "device_topology.cpp",
        "runtime_types.cpp",
        "native_runtime.cpp",
        "gang_completion.cpp",
        "triangle_count_plan.cpp",
        "shared_device_array_catalog.cpp",
    ]
    subprocess.run(
        [
            compiler,
            "-std=c++11",
            "-pthread",
            "-I",
            tmp,
            "-I",
            runtime,
            "check.cpp",
            *(runtime / f for f in sources),
            "-o",
            "check",
        ],
        cwd=tmp,
        check=True,
        timeout=90,
    )
    return tmp / "check"


@pytest.mark.parametrize(
    "case", ["shutdown", "start", "triangles", "resources", "allocations", "catalog"]
)
def test_runtime(runtime_check, case):
    subprocess.run(
        [runtime_check, case], cwd=runtime_check.parent, check=True, timeout=15
    )


# Only the device discovery and thread binding calls need stand-ins.
_CUDA = r"""
using cudaError_t = int;
const int cudaSuccess = 0;
struct cudaDeviceProp {
    char name[2] = {};
    int totalGlobalMem = 0, major = 0, minor = 0, multiProcessorCount = 0;
    int warpSize = 0, unifiedAddressing = 0;
};
inline int& current() { static thread_local int id = -1; return id; }
inline int cudaSetDevice(int id) { current() = id; return 0; }
inline int cudaGetDevice(int* id) { *id = current(); return 0; }
inline int cudaGetDeviceCount(int* count) { *count = 2; return 0; }
inline int cudaGetDeviceProperties(cudaDeviceProp*, int) { return 0; }
inline int cudaDeviceGetPCIBusId(char*, int, int) { return 0; }
inline int cudaDeviceCanAccessPeer(int* value, int, int) { *value = 1; return 0; }
inline const char* cudaGetErrorName(int) { return "error"; }
inline const char* cudaGetErrorString(int) { return "error"; }
"""


_CHECK = r"""
#include "device_allocation_observer.h"
#include "native_runtime.h"
#include "shared_device_array_catalog.h"
#include "triangle_count_plan.h"
#include <cassert>
#include <chrono>
#include <stdexcept>
using namespace gpu_easygraph::runtime;

void shutdown(int blocked, bool drain) {
    auto rt = NativeRuntime::create_for_testing({0, 1}, [](int) {});
    std::promise<void> entered, release;
    auto gate = release.get_future();
    auto hold = [&](int id) {
        if (id == blocked) {
            entered.set_value();
            gate.wait();
        }
    };
    auto first = rt->submit_gang(rt->device_group(), {hold, hold});
    entered.get_future().get();
    first.completions[1 - blocked].get();
    std::atomic<int> ran(0);
    auto rank = [&](int id) { ran.fetch_or(1 << id); };
    auto gang = rt->submit_gang(rt->device_group(), {rank, rank});
    // The other worker has picked up the gang and cannot pass its barrier.
    for (;;) {
        auto peer = rt->status().workers[1 - blocked];
        if (peer.active && !peer.queued_tasks) break;
        std::this_thread::yield();
    }
    auto next = rt->submit_gang(DeviceGroup({1 - blocked}), {[&](int) { ran.fetch_or(4); }});
    if (!drain && blocked == 0) {
        // Drop the future so discarding this task pauses shutdown while the
        // peer can leave the cancelled barrier and pick up its next task.
        std::shared_ptr<void> pause(nullptr, [&](void*) {
            while (rt->status().workers[1].running &&
                   next.completions[0].wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                std::this_thread::yield();
        });
        rt->submit_gang(DeviceGroup({0}), {[pause](int) {}});
    }
    auto closing = std::async(std::launch::async, [&] { rt->shutdown(drain); });
    while (rt->status().running) std::this_thread::yield();
    if (!drain) {
        for (auto& f : gang.completions) {
            assert(f.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
            try { f.get(); assert(false); } catch (const std::exception&) {}
        }
    }
    release.set_value();
    first.completions[blocked].get();
    closing.get();
    assert(ran == (drain ? 7 : 0));
    if (drain) {
        for (auto& f : gang.completions) f.get();
        next.completions[0].get();
    } else {
        try { next.completions[0].get(); assert(false); } catch (const std::exception&) {}
    }
}

void start() {
    RuntimeManager manager;
    using Backend = CommunicationBackend;
    const auto host = parse_communication_backend("host");
    for (int i = 0; i < 2; ++i)
        assert(manager.start({0}, host).backend == Backend::None);
    assert(manager.start({}, Backend::Auto).backend == Backend::None);
    try { manager.start({1}, host); assert(false); }
    catch (const std::runtime_error&) {}
    assert(manager.ping() == std::vector<int>({0}));
    manager.shutdown(true);
    assert(manager.start({1, 0}, host).backend == host);
    assert(manager.start({0, 1}, host).backend == host);
    assert(manager.start({}, Backend::Auto).backend == host);
    try { manager.start({0, 1}, Backend::PeerToPeer); assert(false); }
    catch (const std::runtime_error&) {}
    assert(manager.ping() == std::vector<int>({0, 1}));
}

void triangles() {
    // All sorted loop-free four-vertex CSRs, including balanced asymmetric
    // inputs. Count triples directly, independently of orientation and cuts.
    for (int mask = 0; mask < (1 << 12); ++mask) {
        bool edge[4][4] = {};
        int row[5] = {}, col[12], arcs = 0, bit = 1;
        for (int u = 0; u < 4; ++u) {
            for (int v = 0; v < 4; ++v) if (u != v) {
                if (mask & bit) { edge[u][v] = true; col[arcs++] = v; }
                bit <<= 1;
            }
            row[u + 1] = arcs;
        }
        bool symmetric = true;
        unsigned expected = 0;
        for (int u = 0; u < 4; ++u) for (int v = u + 1; v < 4; ++v) {
            if (edge[u][v] != edge[v][u]) symmetric = false;
            for (int w = v + 1; w < 4; ++w)
                expected += edge[u][v] && edge[u][w] && edge[v][w];
        }
        for (auto policy : {"range", "edge_work"}) for (int parts : {1, 2}) {
            try {
                auto plan = make_triangle_plan(row, 5, col, arcs, parts, policy);
                assert(symmetric && plan.vertex_count == 4);
                std::uint64_t total = 0;
                for (auto owner : plan.owners) total += triangle_plan_cpu_count(plan, owner);
                assert(total == expected);
            } catch (const std::invalid_argument&) { assert(!symmetric); }
        }
    }
}

void resources() {
    const int row[] = {0, 2, 4, 6}, col[] = {1, 2, 0, 2, 0, 1};
    auto prepare = [&] { return make_triangle_plan(row, 4, col, 6, 2, "range"); };
    auto key = [](const TriangleHostPlan& plan) {
        return "triangle_count_v1:" + std::to_string(plan.identity) + ":";
    };
    auto build = [] { return std::make_shared<int>(42); };
    auto survivor = prepare();
    RuntimeManager manager;
    manager.start({0, 1}, CommunicationBackend::HostStaging);
    std::weak_ptr<void> other = manager.acquire_resident_resource(key(survivor)+"0:0:1", build);
    std::weak_ptr<void> pool = manager.acquire_resident_resource("pool", build);
    for (int i = 0; i < 32; ++i) {
        auto plan = prepare();
        auto copy = plan;
        const auto group = key(plan) + "0:0:1";
        bool hit = true;
        auto lease = manager.acquire_resident_resource(group, build, &hit);
        assert(!hit);
        std::weak_ptr<void> parallel = lease;
        std::weak_ptr<void> serial = manager.acquire_resident_resource(key(plan)+"1:0", build);
        plan = {};
        assert(manager.acquire_resident_resource(group, build, &hit) == lease && hit);
        assert(!serial.expired());
        copy = {};
        assert(serial.expired() && !parallel.expired());
        lease.reset();
        assert(parallel.expired() && !other.expired() && !pool.expired());
    }
    manager.shutdown(true);
    assert(other.expired() && pool.expired());
    manager.start({0, 1}, CommunicationBackend::HostStaging);
    bool hit = true;
    other = manager.acquire_resident_resource(key(survivor)+"0:0:1", build, &hit);
    assert(!hit && !other.expired());
    survivor = {};
    assert(other.expired());
}

void allocations() {
    std::uint64_t storage = 0;
    const auto old = observe_device_allocation(0, &storage, 4);
    begin_observed_device_free(0, &storage, old);
    // The allocator has handed the address back to the worker before the
    // releasing caller reports success. Another device can still use it.
    std::promise<void> entered;
    auto reuse = std::async(std::launch::async, [&] {
        entered.set_value();
        return observe_device_allocation(0, &storage, 8);
    });
    entered.get_future().get();
    assert(reuse.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout);
    observe_device_allocation(1, &storage, 4);
    observe_device_free(0, &storage, true);
    const auto current = reuse.get();
    assert(current != old && observed_allocation_generation(0, &storage, 8) == current);
    const auto stats = device_allocation_observation(0);
    assert(stats.live_count == 1 && stats.live_bytes == 8 && stats.peak_bytes == 8);
    assert(stats.allocated_bytes == 12 && stats.freed_bytes == 4 && !stats.free_errors);
    begin_observed_device_free(0, &storage, current);
    observe_device_free(0, &storage, false);
    try { observe_device_allocation(0, &storage, 8); assert(false); }
    catch (const std::runtime_error&) {}
    assert(device_allocation_observation(0).free_errors == 1);
    observe_device_free(0, &storage, true);
    observe_device_free(1, &storage, true);
}

void catalog() {
    auto key = [](int i) {
        SharedArrayKey k;
        k.device_id = 0; k.bytes = sizeof(int);
        k.sha256 = std::string(64, 'a'); k.compatibility = std::to_string(i);
        return k;
    };
    auto build = [](const SharedArrayKey& k) {
        auto p = std::make_shared<int>(7);
        return std::make_shared<SharedDeviceArray>(k, p.get(), p);
    };
    SharedDeviceArrayCatalog cache(1024 * sizeof(int));
    auto held = cache.acquire(key(0), build).array;
    auto owner = std::make_shared<int>(9);
    cache.acquire(key(1), [&](const SharedArrayKey& k) {
        return std::make_shared<SharedDeviceArray>(k, owner.get(), owner);
    });
    for (int i = 2; i < 1024; ++i) cache.acquire(key(i), build);
    ManagedEvictRecord receipt;
    cache.release_managed_idle(receipt);
    assert(receipt.idle_catalog_released_entries == 1022);
    assert(receipt.idle_catalog_released_bytes == 1022 * sizeof(int));
    assert(cache.stats().evictions == 1022 && cache.stats().active_entries == 2);
    ManagedStateInventory inventory(0);
    cache.append_managed_inventory(inventory);
    assert(inventory.allocations.size() == 2);
    for (const auto& entry : inventory.allocations)
        assert(entry.second.catalog_external_references == 1);
    assert(cache.find_existing(key(0)).array == held);
    auto next = key(1); next.sha256[0] = 'b';
    std::weak_ptr<SharedDeviceArray> old = cache.find_existing(key(1)).array;
    int patches = 0;
    auto patch = [&](void* p) {
        assert(old.expired());
        ++patches;
        *static_cast<int*>(p) = 10;
    };
    assert(!cache.reuse_idle(key(1), next, patch).array && *owner == 9 && !patches);
    owner.reset();
    {
        auto reused = cache.reuse_idle(key(1), next, patch);
        assert(patches == 1 && reused.retained && reused.array);
        assert(*static_cast<int*>(reused.array->data()) == 10);
        assert(cache.find_existing(next).array == reused.array);
        assert(!cache.find_existing(key(1)).cache_hit);
    }
    held.reset();
    cache.find_existing(key(0));
    cache.set_budget_bytes(sizeof(int));
    assert(!cache.find_existing(next).cache_hit && cache.find_existing(key(0)).cache_hit);
    cache.release_managed_idle(receipt);
    assert(receipt.idle_catalog_released_entries == 1023);
    assert(cache.stats().evictions == 1024 && !cache.stats().retained_bytes);
}

int main(int, char** argv) {
    const std::string name(argv[1]);
    if (name == "shutdown") {
        for (int id : {0, 1}) for (bool drain : {false, true}) shutdown(id, drain);
    } else if (name == "start") start();
    else if (name == "triangles") triangles();
    else if (name == "resources") resources();
    else if (name == "allocations") allocations();
    else if (name == "catalog") catalog();
    else assert(false);
}
"""
