"""Exercise the worker's real SSSP registry and allocation ledger without a GPU."""

import os
import shlex
import subprocess
import tempfile

from pathlib import Path

import pytest


# Back CUDA allocations with host memory. No kernels run in these state tests.
_CUDA = r"""
#pragma once
#include <cstdlib>
#include <cstring>
using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
enum { cudaSuccess, cudaErrorMemoryAllocation, cudaMemcpyHostToDevice, cudaMemcpyDeviceToDevice };
inline const char* cudaGetErrorName(int) { return "error"; }
inline const char* cudaGetErrorString(int) { return "error"; }
inline int cudaGetDevice(int* d) { *d = 0; return 0; }
int cudaMalloc(void** p, std::size_t n);
inline int cudaFree(void* p) { std::free(p); return 0; }
inline int cudaMemcpy(void* dst, const void* src, std::size_t n, int) {
    std::memcpy(dst, src, n);
    return 0;
}
inline int cudaStreamSynchronize(cudaStream_t) { return 0; }
inline int cudaDeviceSynchronize() { return 0; }
inline int cudaSetDevice(...) { std::abort(); }
inline int cudaGetLastError() { return cudaSuccess; }
inline int cudaMemGetInfo(...) { std::abort(); }
inline int cudaMemcpyAsync(...) { std::abort(); }
inline int cudaEventCreate(...) { std::abort(); }
inline int cudaEventDestroy(...) { std::abort(); }
inline int cudaEventRecord(...) { std::abort(); }
inline int cudaEventSynchronize(...) { std::abort(); }
inline int cudaEventElapsedTime(...) { std::abort(); }
"""

_PROGRAM = r"""
#undef NDEBUG
#include "partitioned_sssp_state.h"
#include "single_owner_sssp_contract.h"
#include <cassert>
using namespace gpu_easygraph::runtime;

std::size_t allocation_limit = 0;
int cudaMalloc(void** p, std::size_t n) {
    if (allocation_limit &&
        device_allocation_observation(0).live_bytes + n > allocation_limit) {
        *p = nullptr;
        return cudaErrorMemoryAllocation;
    }
    *p = std::malloc(n);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}

extern "C" int eggpu_dynamic_expand_f64(double*, const unsigned char*, std::size_t, int) {
    std::abort();
}
extern "C" int eggpu_dynamic_scatter_f64(double*, const int*, const double*, std::size_t) {
    std::abort();
}

SsspPartitionUpload partition(const std::string& name, int rank = 0) {
    SsspPartitionUpload p;
    p.device_id = 0;
    p.device_group = {0};
    p.partition_id = rank;
    p.graph_identity_text = name;
    p.graph_identity = stable_signature64(name);
    p.view_signature = "weighted";
    p.owned_vertex_count = 2;
    p.offsets = {0, 1, 2};
    p.indices = {2, 0};
    p.weights = {1.25, 3.5};
    p.owners = {rank, rank, 1-rank};
    p.halo_route_slots = {-1, -1, 0};
    p.route_destination_ranks = {1-rank};
    p.route_owner_local_ids = {0};
    p.outgoing_route_offsets = p.incoming_route_offsets = {0, std::size_t(rank), 1};
    p.topology_compatibility = p.ownership_compatibility = p.weight_compatibility =
        std::to_string(rank);
    p.offsets_sha256 = p.indices_sha256 = p.weights_sha256 = p.owners_sha256 =
        std::string(64, 'a');
    return p;
}

auto& registry = partitioned_sssp_state_registry();

ManagedStateInventory inventory() {
    ManagedStateInventory inv(0);
    registry.append_managed_inventory(inv);
    shared_device_array_catalog().append_managed_inventory(inv);
    assert(inv.bytes() == device_allocation_observation(0).live_bytes);
    for (const auto& row : inv.allocations) {
        const auto& a = row.second;
        if (a.catalog_retained)
            assert(a.catalog_external_references == a.inventoried_shared_references);
    }
    for (const auto& row : inv.owners) {
        const auto& w = row.second;
        if (w.policy != "per_view") continue;
        const auto& v = inv.owners.at(w.parent_owner_id);
        assert(v.kind == "view" && w.graph_id == v.graph_id);
        assert(w.generation == v.generation && w.partition_id == v.partition_id);
    }
    return inv;
}

void generations() {
    auto a = partition("A");
    auto old = registry.acquire(a);
    const auto id = old->managed_owner_id();
    const auto scratch = registry.workspace(old)->managed_owner_id();
    auto reader = registry.hold_graph_views("A", 0);
    old.reset();
    assert(reader.size() == 1);
    auto b = partition("B");
    b.weights = {8., 3.5};
    b.weights_sha256 = std::string(64, 'b');
    b.view_signature = "changed";
    registry.workspace(registry.acquire(b));
    auto x = a;
    x.generation = 2;
    auto invalid = x;
    invalid.route_destination_ranks = {0};
    try {
        registry.acquire(invalid);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(inventory().owners.count(id));
    bool hit = true;
    auto latest = registry.acquire(x, &hit);
    assert(!hit && latest != reader.front());
    auto workspace = registry.workspace(latest);
    const auto& first = reader.front()->view();
    assert(static_cast<const double*>(first.weights)[0] == 1.25);
    assert(first.weights == latest->view().weights);
    assert(first.halo_route_slots != latest->view().halo_route_slots);
    assert(first.route_owner_local_ids != latest->view().route_owner_local_ids);
    // Three offsets, two indices, three owners, three slots and one target.
    assert(!first.route_destination_ranks);
    assert(latest->resident_bytes() == 12 * sizeof(int) + 2 * sizeof(double));
    assert(registry.resident_view_count() == 2 && registry.workspace_count() == 2);
    const auto state = inventory();
    assert(state.owners.at(id).active_leases == 1);
    assert(state.owners.at(scratch).parent_owner_id == id);
    assert(state.owners.at(workspace->managed_owner_id()).parent_owner_id ==
           latest->managed_owner_id());
    ManagedEvictRecord receipt;
    registry.managed_evict({id}, false, receipt);
    assert(receipt.skipped_active == std::vector<std::string>{id});
    reader.clear();
    const bool reused = registry.acquire(x, &hit) == latest;
    assert(reused && hit);
    assert(!inventory().owners.count(id) && registry.workspace_count() == 1);

    const auto parent = latest->managed_owner_id();
    latest.reset();
    auto next = registry.acquire(a);
    assert(inventory().owners.count(parent));  // Only the workspace is leased.
    workspace.reset();
    registry.managed_evict({parent}, false, receipt);
    assert(receipt.removed == std::vector<std::string>{parent});
    assert(registry.resident_view_count() == 1 && registry.workspace_count() == 0);
}

void recency() {
    auto a = partition("A");
    auto b = partition("B");
    b.graph_identity = a.graph_identity;  // Same numeric key, distinct graph IDs.
    auto held = registry.acquire(a);
    registry.workspace(held);
    registry.workspace(registry.acquire(b));
    assert(registry.resident_view_count() == 2 && registry.workspace_count() == 2);
    auto c = partition("C");
    registry.acquire(c);
    assert(registry.hold_graph_views("B", 0).empty());
    held.reset();
    registry.acquire(partition("D"));
    assert(registry.hold_graph_views("A", 0).empty());
    assert(registry.workspace_count() == 0);
    registry.acquire(c);
    ++c.generation;
    registry.acquire(c);
    assert(registry.hold_graph_views("C", 0).empty());
    assert(registry.hold_graph_views("D", 0).size() == 1);
}

void quota() {
    auto reader = registry.acquire(partition("A"));
    const auto scratch = registry.workspace(reader)->managed_owner_id();
    auto busy = registry.workspace(registry.acquire(partition("B")));
    // Exactly two view/workspace pairs fit. Each is leased on just one side.
    allocation_limit = inventory().bytes();
    const auto x = partition("X");
    try {
        registry.acquire(x);
        assert(false);
    } catch (const std::runtime_error&) {}

    busy.reset();
    auto next = registry.acquire(x);
    registry.workspace(next);
    const auto state = inventory();
    assert(state.bytes() == allocation_limit && state.owners.count(scratch));
    assert(state.owners.count(next->managed_owner_id()));
    assert(registry.hold_graph_views("B", 0).empty());
}

void serial() {
    for (const auto name : {"A", "B", "C"}) {
        auto left = registry.acquire(partition(name));
        auto first = registry.workspace(left);
        auto right = registry.acquire(partition(name, 1));
        auto second = registry.workspace(right);
        assert(first->distances() != second->distances());
        assert(registry.resident_view_count() == 2);
    }
    auto d = partition("D");
    auto last = registry.acquire(d);
    registry.workspace(last);
    SharedArrayCallStats stats;
    bool hit = false;
    const bool reused = registry.acquire(d, &hit, &stats) == last;
    assert(reused && hit);
    assert(!stats.all_retained && stats.retained_bytes == 0 && stats.new_bytes == 0);
    assert(registry.resident_view_count() == 1 && registry.workspace_count() == 1);
    auto state = inventory();
    assert(state.counters.at("sssp_pool_active_fallbacks") ==
           (managed_workspace_per_worker() ? 3U : 0U));
    assert(state.owners.at(last->managed_owner_id()).graph_id == "D");
}

void engines() {
    auto p = partition("single");
    p.owners = {0, 0};
    p.indices = {1, 0};
    p.halo_route_slots = {-1, -1};
    p.route_owner_local_ids = p.route_destination_ranks = std::vector<int>();
    p.outgoing_route_offsets = p.incoming_route_offsets = {0, 0};
    auto view = registry.acquire(p);
    const auto before = device_allocation_observation(0).allocated_bytes;
    auto work = registry.workspace(view, true);
    work->ensure_single_owner_scratch(2);
    const auto bytes = 2 * sizeof(double) + single_owner_sssp_workspace_bytes(2);
    assert(device_allocation_observation(0).allocated_bytes - before == bytes);
    assert(work->capacity_bytes() == bytes && !work->settled());
    assert(!work->frontier_count() && !work->minimum_bucket() && !work->send_counts());
    assert(inventory().bytes() == view->resident_bytes() + bytes);
    const bool separate = registry.workspace(view)->distances() != work->distances();
    assert(separate);
    work.reset();
    work = registry.workspace(view);
    assert(work->settled() && work->current_frontier() && work->next_frontier());
    assert(work->r_flags() && work->next_flags());
    assert(work->frontier_count() && work->minimum_bucket() && work->send_counts());
    assert(inventory().bytes() == view->resident_bytes() + work->capacity_bytes());
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string mode(argv[1]);
    if (mode == "serial") serial();
    else if (mode == "quota") quota();
    else if (mode == "generations") generations();
    else if (mode == "recency") recency();
    else engines();
    registry.clear();
    shared_device_array_catalog().clear();
    assert(device_allocation_observation(0).live_count == 0);
}
"""


@pytest.fixture(scope="module")
def registry_program():
    runtime = Path(__file__).resolve().parents[2] / "gpu_easygraph" / "runtime"
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        (folder / "cuda_runtime_api.h").write_text(_CUDA, encoding="utf-8")
        (folder / "state.cpp").write_text(_PROGRAM, encoding="utf-8")
        executable = folder / ("state.exe" if os.name == "nt" else "state")
        compiler = os.environ.get("CXX") or ("cl" if os.name == "nt" else "c++")
        command = [compiler]
        if os.name == "posix" and not os.path.isfile(compiler):
            command = shlex.split(compiler)
        if Path(command[0]).stem.lower() in ("cl", "clang-cl"):
            flags = ["/EHsc", "/I", folder, "/I", runtime, "/Fe" + str(executable)]
        else:
            flags = [
                "-std=c++11",
                "-pthread",
                "-I",
                folder,
                "-I",
                runtime,
                "-o",
                executable,
            ]
        subprocess.run(
            [
                *command,
                *flags,
                "state.cpp",
                runtime / "partitioned_sssp_state.cpp",
                runtime / "partitioned_device_state.cpp",
                runtime / "shared_device_array_catalog.cpp",
                runtime / "runtime_types.cpp",
            ],
            check=True,
            cwd=folder,
            timeout=90,
        )
        yield executable


@pytest.mark.parametrize(
    "mode,policy",
    [
        ("generations", "per_view"),
        ("recency", "per_view"),
        ("quota", "per_view"),
        ("serial", "per_view"),
        ("serial", "per_worker"),
        ("engines", "per_view"),
        ("engines", "per_worker"),
    ],
)
def test_sssp_state(registry_program, mode, policy):
    env = dict(
        os.environ,
        EGMGPU_PARTITION_STATE_CACHE_ENTRIES="2" if mode == "recency" else "1",
        EGMGPU_SHARED_DEVICE_CACHE_BYTES="0" if mode in ("serial", "quota") else "4096",
        EGMGPU_WORKSPACE_POLICY=policy,
        EGGPU_DYNAMIC_WEIGHT_ROUTE="persistent_full",
        EGGPU_DENSE_WEIGHT_LEASE="0",
    )
    subprocess.run(
        [registry_program, mode],
        cwd=registry_program.parent,
        env=env,
        check=True,
        timeout=15,
    )
