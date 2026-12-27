"""CPU checks for the C++ registries and host plans, without a CUDA driver."""

import os
import shlex
import subprocess
import tempfile

from pathlib import Path

import pytest


# Only allocations and copies are needed to exercise the worker's ownership
# rules. Limit live bytes using the real DeviceAllocation ledger.
_MEMORY = r"""
#pragma once
#include "device_allocation_observer.h"
#include <cstdlib>
#include <cstring>
using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
enum { cudaSuccess, cudaErrorMemoryAllocation, cudaMemcpyHostToDevice, cudaMemcpyDeviceToDevice };
extern std::size_t limit_bytes;
inline int cudaMalloc(void** p, std::size_t bytes) {
    auto live = gpu_easygraph::runtime::device_allocation_observation(0).live_bytes;
    if (live + bytes > limit_bytes) return cudaErrorMemoryAllocation;
    *p = std::malloc(bytes);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline int cudaFree(void* p) {
    // Once the driver releases an address a different worker may receive it
    // immediately, even before the caller has recorded the free result.
    auto& ledger = gpu_easygraph::runtime::allocation_observation_store();
    {
        std::lock_guard<std::mutex> lock(ledger.mutex);
        auto old = ledger.live.find({0, reinterpret_cast<std::uintptr_t>(p)});
        if (old != ledger.live.end() && !old->second.releasing)
            return cudaErrorMemoryAllocation;
    }
    std::free(p);
    return 0;
}
inline int cudaMemcpy(void* p, const void* q, std::size_t n, int) {
    std::memcpy(p, q, n);
    return 0;
}
inline int cudaMemcpyAsync(void* p, const void* q, std::size_t n, int k, cudaStream_t) {
    return cudaMemcpy(p, q, n, k);
}
inline int cudaGetDevice(int* d) { *d = 0; return 0; }
inline int cudaSetDevice(int d) { return d; }
inline int cudaStreamSynchronize(cudaStream_t) { return 0; }
inline int cudaDeviceSynchronize() { return 0; }
inline int cudaGetLastError() { return 0; }
inline const char* cudaGetErrorName(int) { return "allocation failed"; }
inline const char* cudaGetErrorString(int) { return "test memory limit"; }
inline int cudaMemGetInfo(std::size_t*, std::size_t*) { return 1; }
inline int cudaEventCreate(cudaEvent_t*) { return 1; }
inline int cudaEventRecord(cudaEvent_t, cudaStream_t) { return 1; }
inline int cudaEventSynchronize(cudaEvent_t) { return 1; }
inline int cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t) { return 1; }
inline int cudaEventDestroy(cudaEvent_t) { return 1; }
"""

_CHECKS = r"""
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "partitioned_ego_state.h"
#include "partitioned_host_plan_cache.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>
using namespace gpu_easygraph::runtime;
std::size_t limit_bytes = 1U << 20;
extern "C" int eggpu_dynamic_expand_f64(double*, const unsigned char*, std::size_t, int) {
    return 1;
}
extern "C" int eggpu_dynamic_scatter_f64(double* p, const int* slots, const double* v, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) p[slots[i]] = v[i];
    return 0;
}

PartitionDeviceUpload rank_upload() {
    PartitionDeviceUpload u;
    u.device_group = {0};
    u.device_id = u.partition_id = 0;
    u.graph_identity_text = "A";
    u.graph_identity = stable_signature64(u.graph_identity_text);
    u.view_signature = u.orientation = "incoming";
    u.device_metadata_policy = "pull_only";
    u.owned_vertex_count = u.local_vertex_count = 4;
    u.offsets = std::vector<int>{0,1,2,3,4};
    u.indices = std::vector<int>{3,0,1,2};
    u.owned_out_weight = std::vector<double>(4, 1);
    return u;
}

void registry() {
    { DeviceAllocation owned(0, sizeof(int)); }
    assert(!device_allocation_observation(0).free_errors);
    assert(!device_allocation_observation(0).live_count);
    {
        PartitionWorkspace partial(0);
        limit_bytes = 4 * sizeof(double);
        try { partial.ensure(4, 4); assert(false); }
        catch (const std::runtime_error&) {}
        assert(partial.capacity_bytes() == limit_bytes);
        limit_bytes = 1U << 20;
        partial.ensure(4, 4);
        assert(partial.capacity_bytes() == 14 * sizeof(double));
    }
    auto& r = partitioned_device_state_registry();
    auto u = rank_upload();
    // Exactly one graph fits, including the workspaces of both partitions.
    const auto part_bytes = 9 * sizeof(int) + (4 + 14) * sizeof(double);
    for (int i = 0; i < 4; ++i) {
        u.graph_identity_text = std::to_string(i);
        u.graph_identity = stable_signature64(u.graph_identity_text);
        std::vector<std::shared_ptr<ResidentPartitionView>> views;
        std::vector<std::shared_ptr<PartitionWorkspace>> work;
        const int count = i == 3 ? 1 : 2;
        limit_bytes = count * part_bytes;
        for (int j = 0; j < count; ++j) {
            u.partition_id = j;
            views.push_back(r.acquire(u));
            work.push_back(r.workspace(views.back()));
        }
        assert(r.resident_view_count() == views.size() && r.workspace_count() == work.size());
        assert(device_allocation_observation(0).live_bytes == limit_bytes);
    }
    // Optional scratch must fail without sacrificing a reusable graph.
    auto scratch = DeviceAllocation::try_scratch(0, 1);
    assert(!scratch);
    if (partition_state_cache_capacity() > 1) {
        limit_bytes = 2 * part_bytes;
        r.workspace(r.acquire(rank_upload()));
    }
    const auto allocations = device_allocation_observation(0).allocation_count;
    bool hit = false;
    r.workspace(r.acquire(u, &hit));
    assert(hit && device_allocation_observation(0).allocation_count == allocations);
}

void snapshot() {
    auto& r = partitioned_device_state_registry();
    auto u = rank_upload();
    u.weights = std::vector<double>{1,2,3,4};
    u.owned_out_weight = std::vector<double>{2,3,4,1};
    u.weight_compatibility = "incoming-f64";
    u.weights_sha256.assign(64, 'a');
    u.view_signature = "weighted";
    auto a = r.acquire(u);
    auto id = a->managed_owner_id();
    auto w = r.workspace(a, 3);
    const auto bytes = (4 * 3 + 2 + 3) * sizeof(double);
    assert(w->capacity_bytes() == bytes);
    std::thread reporter([&] {
        for (int i = 0; i < 50000; ++i) assert(w->capacity_bytes() == bytes);
    });
    for (int i = 0; i < 50000; ++i) w->advance_rank();
    reporter.join();
    w->ensure_sparse_send_capacity(2);
    const auto growth = w->ensure_sparse_send_capacity(1);
    assert(!growth);
    assert(w->capacity_bytes() == bytes + 2 * sizeof(double));
    const auto before = a->resident_bytes();
    a->ensure_sparse_halo_maps("plan", {3,1}, {0,1}, nullptr);
    assert(a->resident_bytes() == before + 4 * sizeof(int));
    w.reset();
    auto held = r.hold_graph_views(u.graph_identity_text, 0);
    // The new view fits alongside the snapshot and shares its weights.
    // Its workspace fits only after the old workspace is reclaimed.
    limit_bytes = device_allocation_observation(0).live_bytes + before - u.weights.payload_bytes();
    a.reset();
    ++u.generation;
    auto x = r.acquire(u);
    assert(held.size() == 1 && held[0]->view().weights == x->view().weights);
    auto xid = x->managed_owner_id();
    auto pending = r.workspace(x);
    assert(r.workspace_count() == 1);
    x.reset();
    // Only a workspace lease now protects its parent. Neither it nor the
    // older snapshot may be detached to satisfy another allocation.
    try { DeviceAllocation extra(0, limit_bytes); assert(false); }
    catch (const std::runtime_error&) {}
    ManagedStateInventory inventory(0);
    r.append_managed_inventory(inventory);
    shared_device_array_catalog().append_managed_inventory(inventory);
    assert(inventory.bytes() == device_allocation_observation(0).live_bytes);
    assert(inventory.owners.at(id).active_leases == 1);
    assert(inventory.owners.at(pending->managed_owner_id()).parent_owner_id == xid);
    for (const auto& row : inventory.allocations)
        assert(row.second.catalog_external_references == row.second.inventoried_shared_references);
    ManagedEvictRecord receipt;
    r.managed_evict({id}, false, receipt);
    assert(receipt.skipped_active == std::vector<std::string>{id});
    r.evict(held[0]->state_key(), 0);
    const bool retained = r.hold_graph_views(u.graph_identity_text, 0) == held;
    assert(retained);
    ManagedEvictRecord busy;
    r.managed_evict({xid}, false, busy);
    assert(busy.skipped_active == std::vector<std::string>{xid});
    pending.reset();
    r.managed_evict({xid}, false, receipt);
    assert(receipt.removed == std::vector<std::string>{xid});
    u.weights.set(0, 7);
    u.weights_sha256.assign(64, 'b');
    u.owned_out_weight.set(3, 7);
    ++u.generation;
    auto b = r.acquire(u);
    assert(held[0]->view().weights[0] == 1 && b->view().weights[0] == 7);
    const auto counters = dynamic_weight_counters();
    assert(counters.at("cow_d2d_bytes") == 4 * sizeof(double));
    held.clear();
    b.reset();
    auto base = u.weights.base_lifetime();
    u = PartitionDeviceUpload();
    assert(!base.expired());
    r.clear();
    shared_device_array_catalog().clear();
    assert(base.expired() && device_allocation_observation(0).live_bytes == 0);
}

void ego() {
    const int m = 32768;
    for (int hub : {0, m}) {
        const int x = hub ? 0 : 1, y = m - 1;
        EgoInputPartition p;
        p.device_id = p.partition_id = 0;
        p.offsets.push_back(0);
        for (int i = 0; i <= m + 1; ++i) {
            p.local_to_global.push_back(i);
            if (i != hub && i <= m) p.indices.push_back(hub);
            p.offsets.push_back(p.indices.size());
        }
        p.owned_global_ids = p.local_to_global;
        for (bool triangle : {false, true}) {
            if (triangle) {
                // Add a reciprocal edge, a triangle, a duplicate and a self loop.
                p.indices.insert(p.indices.begin() + p.offsets[hub], x);
                for (int i = hub + 1; i <= m + 2; ++i) ++p.offsets[i];
                p.indices.insert(p.indices.begin() + p.offsets[x], {y,y,x});
                for (int i = x + 1; i <= m + 2; ++i) p.offsets[i] += 3;
            }
            const auto start = std::chrono::steady_clock::now();
            auto plan = build_partitioned_ego_plan({p}, m + 2, "star");
            const auto elapsed = std::chrono::steady_clock::now() - start;
            std::cout << "hub=" << hub << " triangle=" << triangle
                      << " build_seconds=" << std::chrono::duration<double>(elapsed).count() << '\n';
            // For x, mutual strengths are 2 and 1. The two indirect terms
            // are 1/2 via y and 2/(m+1) via the hub.
            const double c = 25./36., d = std::pow((1. + 2./(m+1))/3., 2);
            const double q = c/(c+d);
            const double h = q*std::log2(2*q) + (1-q)*std::log2(2*(1-q));
            const double expected[] = {7./6., 7./18., c+d, h};
            const double center[] = {double(m), 1., 1./m, 0.};
            for (int k = 0; k < 4; ++k) {
                auto values = evaluate_partitioned_ego_plan_cpu(*plan, PartitionedEgoMetric(k),
                    {std::uint64_t(m+1), std::uint64_t(x), std::uint64_t(hub)});
                assert(values.size() == 3 && (k == 3 ? values[0] == 0 : std::isnan(values[0])));
                assert(std::abs(values[1] - (triangle ? expected[k] : double(k != 3))) < 1e-12);
                if (!triangle) assert(std::abs(values[2] - center[k]) < 1e-12);
            }
            EgoPartitionDeviceUpload u;
            u.partition_id = u.device_id = 0;
            u.device_group = {0};
            u.host = &plan->partitions[0];
            u.graph_identity = 2 * hub + triangle;
            u.semantic_key = std::to_string(u.graph_identity);
            limit_bytes = u.host->resident_bytes() + sizeof(int) + 4 * sizeof(double);
            auto& r = partitioned_ego_state_registry();
            auto state = r.acquire(u);
            r.workspace(state)->ensure(1, 4);
            assert(device_allocation_observation(0).live_bytes == limit_bytes);
            if (!triangle) continue;
            // Two views fit, but only one workspace. With spare cache slots
            // the first view should still hit even after releasing its lease.
            limit_bytes += u.host->resident_bytes();
            auto next = u;
            ++next.generation;
            if (partition_state_cache_capacity() > 1) state.reset();
            auto second = r.acquire(next);
            bool hit = false;
            state = r.acquire(u, &hit);
            assert(hit);
            r.workspace(second)->ensure(1, 4);
            assert(r.resident_state_count() == 2 && r.workspace_count() == 1);
            assert(device_allocation_observation(0).live_bytes == limit_bytes);
        }
    }
}

void plans() {
    PartitionedHostPlanCache<int> cache(4);
    auto key = make_partitioned_host_plan_cache_key(PartitionedHostPlanAlgorithm::Ego,
        "A", 1, std::string(64,'a'), std::string(64,'b'), false, "", 3, 2, {0});
    std::promise<void> started, resume;
    auto first = std::async(std::launch::async, [&] {
        return cache.acquire(key, [&] {
            started.set_value();
            resume.get_future().wait();
            return std::make_shared<int>(42);
        });
    });
    started.get_future().wait();
    auto other = [] { return std::make_shared<int>(7); };
    for (int i = 0; i < 4; ++i) {
        auto next = key;
        next.graph_id = std::to_string(i);
        cache.acquire(next, other);
    }
    assert(cache.stats().entries == 4 && cache.stats().evictions == 0);
    auto waiter = std::async(std::launch::async, [&] { return cache.acquire(key, other); });
    while (!cache.stats().waiters && waiter.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        std::this_thread::yield();
    resume.set_value();
    auto a = first.get(), b = waiter.get();
    assert(a.builder && b.waiter && *a.plan == 42 && a.plan == b.plan);
    assert(cache.stats().builders == 5 && cache.stats().entries == 4 && cache.stats().evictions == 1);
    auto hit = cache.acquire(key, other);
    assert(hit.cache_hit);
    ++key.generation;
    auto newer = key;
    ++newer.generation;
    cache.acquire(key, [&] {
        cache.acquire(newer, other);
        return std::make_shared<int>(1);
    });
    hit = cache.acquire(newer, other);
    auto stale = cache.acquire(key, other);
    assert(hit.cache_hit && stale.builder);
    cache.clear();
    cache.acquire(key, [&] {
        cache.forget(key.graph_id, key.generation, key.view_signature);
        return other();
    });
    assert(cache.stats().entries == 0);
    cache.acquire(key, [&] {
        cache.clear();
        cache.acquire(key, other);
        return std::make_shared<int>(1);
    });
    hit = cache.acquire(key, other);
    assert(hit.cache_hit && *hit.plan == 7);
    try {
        cache.acquire(newer, [] { return std::shared_ptr<const int>(); });
        assert(false);
    } catch (const std::runtime_error&) {}
    auto restarted = cache.acquire(key, other);
    assert(restarted.entry_count == 1);
    auto retry = cache.acquire(newer, other);
    assert(cache.stats().build_failures == 1 && retry.builder);

    cache.forget(newer.graph_id, newer.generation, newer.view_signature);
    auto oldest = key;
    --oldest.generation;
    std::promise<void> building, finish;
    auto slow = std::async(std::launch::async, [&] {
        return cache.acquire(oldest, [&] {
            building.set_value();
            finish.get_future().wait();
            return std::make_shared<int>(1);
        });
    });
    building.get_future().wait();
    cache.acquire(newer, other);
    cache.forget(newer.graph_id, newer.generation, newer.view_signature);
    // The old build is still in flight. Neither it nor an intermediate
    // generation may publish after the newest generation is forgotten.
    auto middle = cache.acquire(key, other);
    finish.set_value();
    auto late = slow.get();
    assert(*late.plan == 1 && middle.entry_count == 0 && late.entry_count == 0);
    // A forgotten snapshot must not pin its graph id across lifetimes.
    cache.acquire(key, other);
    hit = cache.acquire(key, other);
    assert(hit.cache_hit);
}

int main(int, char** argv) {
    const std::string test(argv[1]);
    if (test == "registry") registry();
    else if (test == "snapshot") snapshot();
    else if (test == "ego") ego();
    else if (test == "plans") plans();
    else return 1;
}
"""


@pytest.fixture(scope="module")
def executable():
    runtime = Path(__file__).resolve().parents[2] / "gpu_easygraph" / "runtime"
    sources = [
        "partitioned_device_state.cpp",
        "partitioned_ego_state.cpp",
        "partitioned_ego_plan.cpp",
        "partitioned_host_plan_cache.cpp",
        "runtime_types.cpp",
        "shared_device_array_catalog.cpp",
    ]
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "cuda_runtime_api.h").write_text(_MEMORY, encoding="utf-8")
        (root / "checks.cpp").write_text(_CHECKS, encoding="utf-8")
        if os.name == "nt":
            command = [
                "cl",
                "/EHsc",
                "/O2",
                "/I.",
                "/I" + str(runtime),
                "/Fe:checks.exe",
            ]
        else:
            command = shlex.split(os.environ.get("CXX", "c++")) + [
                "-std=c++11",
                "-O2",
                "-pthread",
                "-I.",
                "-I",
                str(runtime),
                "-o",
                "checks",
            ]
        subprocess.run(
            command + ["checks.cpp"] + [str(runtime / name) for name in sources],
            cwd=root,
            env=dict(os.environ, TMPDIR=folder),
            check=True,
            timeout=120,
        )
        yield root / ("checks.exe" if os.name == "nt" else "checks")


@pytest.mark.parametrize(
    "case,route,capacity",
    [
        ("registry", "persistent_full", "1"),
        ("registry", "persistent_full", None),
        ("snapshot", "lazy_sparse_cow", "1"),
        ("snapshot", "lease_sparse", None),
        ("ego", "persistent_full", "1"),
        ("ego", "persistent_full", None),
        ("plans", "persistent_full", None),
    ],
)
def test_partition_state(executable, case, route, capacity):
    env = dict(
        os.environ,
        EGMGPU_WORKSPACE_POLICY="per_view",
        EGMGPU_SHARED_DEVICE_CACHE_BYTES="4096",
        EGGPU_DYNAMIC_WEIGHT_ROUTE=route,
        EGGPU_DENSE_WEIGHT_LEASE="0",
    )
    if capacity is None:
        env.pop("EGMGPU_PARTITION_STATE_CACHE_ENTRIES", None)
    else:
        env["EGMGPU_PARTITION_STATE_CACHE_ENTRIES"] = capacity
    subprocess.run(
        [str(executable), case], cwd=executable.parent, env=env, check=True, timeout=20
    )
