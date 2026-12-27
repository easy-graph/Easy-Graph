"""Host allocation faults under pytest. Run this file directly for native CUDA."""

import os
import subprocess
import sys

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import numpy as np


def test_workspace_lifetime(tmp_path):
    """Exercise the actual worker registry without a CUDA context or an extension."""
    runtime = Path(__file__).resolve().parents[2] / "gpu_easygraph" / "runtime"
    (tmp_path / "cuda_runtime_api.h").write_text(_CUDA)
    source = tmp_path / "workspace.cpp"
    source.write_text(_WORKSPACE)
    compiler = os.environ.get("CXX", "cl" if os.name == "nt" else "c++")
    binary = tmp_path / ("workspace.exe" if os.name == "nt" else "workspace")
    sources = [
        source,
        runtime / "partitioned_bfs_state.cpp",
        runtime / "partitioned_bfs_plan.cpp",
        runtime / "runtime_types.cpp",
        runtime / "shared_device_array_catalog.cpp",
    ]
    if Path(compiler).stem.lower() in ("cl", "clang-cl"):
        flags = ["/EHsc", f"/I{tmp_path}", f"/I{runtime}", f"/Fe{binary}"]
    else:
        flags = ["-std=c++11", "-I", tmp_path, "-I", runtime, "-o", binary]
    subprocess.run([compiler, *flags, *sources], cwd=tmp_path, check=True)
    for policy in ("per_view", "per_worker"):
        subprocess.run(
            [binary],
            cwd=tmp_path,
            check=True,
            env=dict(
                os.environ,
                EGMGPU_WORKSPACE_POLICY=policy,
                EGMGPU_PARTITION_STATE_CACHE_ENTRIES="4",
            ),
        )


_CUDA = r"""
#pragma once
#include <cstring>
using cudaStream_t = void*;
using cudaError_t = int;
enum {cudaSuccess, cudaMemcpyHostToDevice, cudaDevAttrMultiProcessorCount};
inline const char* cudaGetErrorName(int) { return "test"; }
inline const char* cudaGetErrorString(int) { return "test"; }
extern void* pending_upload;
extern int fail_copy;
inline int cudaStreamSynchronize(void* stream) {
    if (!stream) pending_upload = nullptr;
    return 0;
}
inline int cudaGetDevice(int* d) { *d = 0; return 0; }
inline int cudaDeviceGetAttribute(int* n, int, int) { *n = 1; return 0; }
inline int cudaMemcpy(void* dst, const void* src, std::size_t n, int) {
    if (fail_copy && !--fail_copy) return 1;
    pending_upload = dst;
    std::memcpy(dst, src, n);
    return 0;
}
"""


_WORKSPACE = r"""
#include "partitioned_bfs_plan.h"
#include "partitioned_bfs_state.h"
#include <algorithm>
#include <cassert>
#include <new>
#include <numeric>
void* pending_upload = nullptr;
int fail_copy = 0;
namespace gpu_easygraph { namespace runtime {
std::size_t live = 0, budget = SIZE_MAX, allocations = 0;
int fail_at = 0;
DeviceAllocation::DeviceAllocation(int d, std::size_t n) : device_id_(d), bytes_(n) {
    if ((fail_at && !--fail_at) || live + n > budget) throw std::bad_alloc();
    pointer_ = ::operator new(n);
    live += n;
    ++allocations;
}
DeviceAllocation::~DeviceAllocation() {
    assert(pointer_ != pending_upload);
    live -= bytes_;
    ::operator delete(pointer_);
}
void* DeviceAllocation::data() const { return pointer_; }
std::size_t DeviceAllocation::bytes() const { return bytes_; }
std::uint64_t stable_signature64(const std::string& s) { return std::hash<std::string>()(s); }
std::shared_ptr<SharedDeviceArray> upload_verified_shared_device_array(
    int, SharedArrayKind, const std::string&, const std::string&, const void* src,
    std::size_t n, const char*, SharedArrayAcquireResult* r, const ExactWeightPatch*,
    const easygraph::egmgpu::WeightColumn*, bool) {
    if (!n) return {};
    SharedArrayKey key;
    key.bytes = n;
    auto storage = std::make_shared<DeviceAllocation>(0, n);
    std::memcpy(storage->data(), src, n);
    r->retained = true;
    return std::make_shared<SharedDeviceArray>(key, storage->data(), storage);
}
}}  // namespace gpu_easygraph::runtime

using namespace gpu_easygraph::runtime;
BfsPartitionUpload graph(int n, int generation = 1) {
    BfsPartitionUpload g;
    g.graph_identity = n;
    g.graph_identity_text = std::to_string(n);
    g.generation = generation;
    g.view_signature = "empty";
    g.partition_id = g.device_id = 0;
    g.device_group = {0};
    g.owned_vertex_count = n;
    g.owners = std::vector<int>(n, 0);
    g.offsets = std::vector<int>(n+1, 0);
    g.outgoing_route_offsets = g.incoming_route_offsets = {0,0};
    g.outgoing_dense_word_offsets = g.incoming_dense_word_offsets = {0,0};
    return g;
}

void check_snapshots() {
    PartitionedBfsStateRegistry registry;
    int step = 0;
    for (int version : {2, 1, 1, 2}) {
        auto g = graph(3, version);
        g.view_signature = version == 1 ? "chain" : "shortcut";
        g.offsets = std::vector<int>{0, 1, 2, 2};
        g.indices = std::vector<int>{version, 2};
        const auto before = allocations;
        bool hit = false;
        auto view = registry.acquire(g, &hit);
        auto work = registry.workspace(view);
        assert(hit == (step >= 2));
        ++step;
        assert((allocations == before) == hit);

        // Read the retained CSR through the test allocator, including on hits.
        const auto& v = view->view();
        BfsHostPartition p{};
        p.owned_vertex_count = v.owned_vertex_count;
        p.local_to_global = std::vector<std::uint64_t>{0, 1, 2};
        p.owners = g.owners;
        p.offsets = std::vector<int>(v.offsets, v.offsets + v.owned_vertex_count + 1);
        p.indices = std::vector<int>(v.indices, v.indices + v.adjacency_count);
        const auto distances = partitioned_bfs_reference(build_partitioned_bfs_plan({p}, 3), 0);
        assert(distances == (version == 1 ? std::vector<std::int64_t>{0, 1, 2}
                                         : std::vector<std::int64_t>{0, -1, 1}));
    }
}

// Rank zero of two equal partitions. Dense pull always needs peer bitmaps.
BfsPartitionUpload two_ranks(int n, bool cut) {
    auto g = graph(n);
    g.device_group = {0, 1};
    g.incoming_route_offsets = g.outgoing_route_offsets = {0, 0, 0};
    g.incoming_dense_word_offsets = g.outgoing_dense_word_offsets =
        {0, 0, bfs_bitmap_word_count(n)};
    if (cut) {
        g.view_signature = "cut";
        std::vector<int> ids(n), owners(2 * n, 0);
        std::fill(owners.begin() + n, owners.end(), 1);
        g.owners = owners;
        std::iota(ids.begin(), ids.end(), n);
        g.indices = ids;
        std::iota(ids.begin(), ids.end(), 0);
        g.halo_route_slots = g.route_owner_local_ids = ids;
        ids.push_back(n);
        g.offsets = ids;
        g.route_destination_ranks.assign(n, 1);
        g.outgoing_route_offsets.back() = n;
    }
    return g;
}

int main() {
    // Owners alternate along 0 -> 1 -> 2, with an isolate and an empty rank.
    BfsHostPartition a{}, b{}, empty{};
    a.partition_id = a.device_id = 0;
    b.partition_id = b.device_id = 1;
    empty.partition_id = empty.device_id = 2;
    empty.offsets = std::vector<int>{0};
    a.owned_vertex_count = b.owned_vertex_count = 2;
    a.offsets = b.offsets = std::vector<int>{0,1,1};
    a.indices = b.indices = std::vector<int>{2};
    a.local_to_global = std::vector<std::uint64_t>{0,2,1};
    b.local_to_global = std::vector<std::uint64_t>{1,3,2};
    a.owners = std::vector<int>{0,0,1};
    b.owners = std::vector<int>{1,1,0};
    const auto plan = build_partitioned_bfs_plan({a,b,empty}, 4);
    const auto distances = merge_partitioned_bfs_owner_distances(plan, {{0,2},{1,INT64_MAX},{}}, INT64_MAX);
    assert(distances == partitioned_bfs_reference(plan, 0));
    assert((distances == std::vector<std::int64_t>{0,1,2,-1}));
    assert(plan.route(2,0).capacity() == 0);
    assert(build_bfs_dense_route_layout(plan, 2).outgoing_word_count() == 2);

    PartitionedBfsStateRegistry registry;
    // The first route copy still owns its destination when the second fails.
    fail_copy = 2;
    try { registry.acquire(graph(64)); assert(false); } catch (const std::runtime_error&) {}
    assert(!pending_upload && !live && !registry.resident_view_count());
    auto small = registry.acquire(graph(64)), large = registry.acquire(graph(96));
    const auto base = live;
    fail_at = 3;
    try { registry.workspace(large); assert(false); } catch (const std::bad_alloc&) {}
    ManagedStateInventory inventory(0);
    registry.append_managed_inventory(inventory);
    assert(registry.workspace_count() == 0 && inventory.bytes() == base && live == base);
    {
        auto a = registry.workspace(small);
        a->distances()[0] = 42;
        const auto held = live;
        fail_at = 2;
        try { registry.workspace(small); assert(false); } catch (const std::bad_alloc&) {}
        assert(live == held && a->distances()[0] == 42);
        auto b = registry.workspace(small);
        b->distances()[0] = 7;
        assert(a->distances()[0] == 42);
        try { a->dense_send_word_count(SIZE_MAX); assert(false); } catch (const std::out_of_range&) {}
    }
    if (managed_workspace_per_worker()) {
        // Allow exactly the final capacity, with no room for a second distance array.
        {
            BfsPartitionWorkspace reference(0);
            reference.ensure(large->view());
            budget = base + reference.capacity_bytes();
        }
        registry.workspace(large);
        assert(live == budget);
        budget = SIZE_MAX;
        // A split frontier also borrows optional high-degree storage.
        auto star = graph(1025);
        star.view_signature = "star";
        std::vector<int> offsets(1026, 1024), targets(1024);
        offsets.front() = 0;
        std::iota(targets.begin(), targets.end(), 1);
        star.offsets = offsets;
        star.indices = targets;
        auto larger = registry.acquire(star);
        fail_at = 2;
        try { registry.workspace(larger, true); assert(false); } catch (const std::bad_alloc&) {}
        assert(registry.workspace_count() == 0);
        registry.workspace(larger, true);
        const auto warm = allocations;
        assert(registry.workspace(larger, true)->high_degree_capacity_bytes() > 0);
        assert(allocations == warm);
        assert(!registry.workspace(small)->high_degree_capacity_bytes());

        PartitionedBfsStateRegistry pool;
        auto cut = pool.acquire(two_ranks(64, true));
        auto local = pool.acquire(two_ranks(96, false));
        const auto views = live;
        pool.workspace(cut);
        assert(live - views == 1580);
        budget = views + 1596;
        auto work = pool.workspace(local);
        assert(live == budget && !work->send_values(1));
        budget = SIZE_MAX;
    } else {
        auto latest = registry.acquire(graph(64, 2));
        assert(registry.workspace_count() == 0);
        registry.workspace(small);
        assert(registry.workspace_count() == 0);
        auto late = registry.acquire(graph(64));
        registry.workspace(late);
        assert(registry.resident_view_count() == 2 && !registry.workspace_count());
        assert(registry.acquire(graph(64, 2)) == latest);
        const auto id = latest->managed_owner_id();
        latest.reset();
        ManagedEvictRecord receipt;
        registry.managed_evict({id}, false, receipt);
        assert(receipt.removed == std::vector<std::string>{id});
        registry.workspace(late);
        assert(!registry.workspace_count());
        registry.acquire(graph(64));
        assert(registry.resident_view_count() == 1);
        // A late copy must not displace the next victim after LRU eviction either.
        registry.clear();
        registry.acquire(graph(64, 2));
        for (int n = 65; n <= 68; ++n) registry.acquire(graph(n));
        registry.acquire(graph(64));
        bool hit = false;
        registry.acquire(graph(65), &hit);
        assert(hit);
    }
    registry.clear();
    small.reset();
    large.reset();
    check_snapshots();
    assert(live == 0);
}
"""


def _check_pinning(first, second, reuse):
    assert not first["host_pinned_cache_hit"]
    assert second["host_pinned_cache_hit"] == reuse
    assert (second["host_pinned_new_allocations"] == 0) == reuse
    for result in (first, second):
        assert result["host_pinned_reuse"] == reuse
        size = result["host_pinned_working_bytes"]
        assert size > 0 and result["host_pinned_retained_bytes"] == (
            size if reuse else 0
        )


def _check_serial(cpp, reuse):
    serial = cpp.cpp_egmgpu_partitioned_bfs_serial
    graph = cpp.cpp_egmgpu_prepare_csr(
        np.minimum(np.arange(9, dtype="i4"), 6),
        np.arange(1, 7, dtype="i4"),
        None,
        list(range(8)),
        "virtual",
        True,
    )
    stats = cpp.cpp_egmgpu_partitioned_host_plan_cache_stats
    before = stats()["bfs"]
    with np.testing.assert_raises_regex(IndexError, "source vertex is outside"):
        serial(graph, 8)
    assert stats()["bfs"] == before
    sparse = serial(graph, 0, frontier_policy="sparse")
    with patch.dict(
        os.environ,
        EGMGPU_BFS_HOST_ASSEMBLY="workers",
        EGMGPU_BFS_RESULT_ASSEMBLY="zeroed",
    ):
        with np.testing.assert_raises_regex(ValueError, "direct result assembly"):
            serial(graph, 0)
        os.environ.update(
            EGMGPU_BFS_RESULT_ASSEMBLY="direct", EGMGPU_BFS_SERIAL_PROFILE="1"
        )
        dense = serial(graph, 0, frontier_policy="dense")
        assert dense["serial_partition_device_seconds"]["owner_combine"] >= 0
        with np.testing.assert_raises_regex(
            RuntimeError, "did not finish within max_iterations"
        ):
            serial(graph, 0, max_iterations=1)
    _check_pinning(sparse, dense, reuse)
    for result in (sparse, dense):
        assert result["owner_combine_launches"] == 6
        assert result["values_dense"].dtype == np.int64
        np.testing.assert_array_equal(result["values_dense"], [0, 1, 2, 3, 4, 5, 6, -1])
    for options in ({"device": -1}, {"dense_vertex_enter": -1.0}):
        with np.testing.assert_raises(ValueError):
            serial(graph, 0, **options)
    isolate = serial(graph, 7)
    assert isolate["owner_combine_launches"] == 0
    np.testing.assert_array_equal(isolate["values_dense"], [-1] * 7 + [0])


def _check_exchange(cpp, devices, backend, reuse):
    bfs = cpp.cpp_egmgpu_partitioned_bfs
    # One directed cut followed by one local edge. Rank 1 never sends back.
    row = np.ones(71, dtype="i4")
    row[0], row[-1] = 0, 2
    graph = cpp.cpp_egmgpu_prepare_csr(
        row, np.array([69, 68], "i4"), None, devices, "cut", True
    )
    expected = np.full(70, np.inf)
    expected[[0, 69, 68]] = [0, 1, 2]
    isolate = np.full(70, np.inf)
    isolate[68] = 0

    ready = Barrier(2)

    def run(source, policy, concurrent=False):
        if concurrent:
            ready.wait()
        result = bfs(
            graph,
            source,
            frontier_policy=policy,
            dense_output=True,
            public_fp64_output=True,
        )
        assert result["communication_backend"] == backend
        assert tuple(p["device_id"] for p in result["per_device"]) == devices
        assert all("output_pinned_allocation_cpu" in p for p in result["per_device"])
        values = result["values_dense"]
        assert values.dtype == np.float64 and values.flags.owndata
        np.testing.assert_array_equal(values, expected if source == 0 else isolate)
        return result

    first, second = run(0, "dense"), run(68, "dense")
    _check_pinning(first, second, reuse)
    logical = 8 if len(devices) > 1 else 0  # 35 destination IDs in two words.
    assert first["dense_logical_communication_bytes"] == logical
    assert first["payload_transfer_bytes"] == logical * (
        2 if backend == "host_staging" else 1
    )
    assert second["payload_transfer_bytes"] == 0
    with ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(run, 0, "sparse", True),
            pool.submit(run, 68, "dense", True),
        ]
        sparse, dense = (job.result() for job in jobs)
        assert sparse["sparse_logical_messages"] == len(devices) - 1
        assert dense["reachable_vertex_count"] == 1
        if len(devices) == 2:
            # Use long traversals and compare actual worker intervals, excluding
            # caller-side preparation and time waiting for the pinned lease.
            n = 4096
            lanes = [
                cpp.cpp_egmgpu_prepare_csr(
                    np.minimum(np.arange(n + 1, dtype="i4"), n - 1),
                    np.arange(1, n, dtype="i4"),
                    None,
                    [d],
                    "lane",
                    True,
                )
                for d in devices
            ]

            def traverse(g, source):
                ready.wait()
                return bfs(g, source, frontier_policy="sparse", dense_output=True)

            with patch.dict(
                os.environ, EGMGPU_BFS_HOST_USAGE_PROFILE="1", EGMGPU_BFS_PROFILE="0"
            ):
                jobs = [pool.submit(traverse, g, s) for s, g in enumerate(lanes)]
                results = [job.result() for job in jobs]
            windows = [
                r["per_device"][0]["thread_usage"]["worker_total"] for r in results
            ]
            assert max(w["begin"]["steady_ns"] for w in windows) < min(
                w["end"]["steady_ns"] for w in windows
            )
            for source, result in enumerate(results):
                np.testing.assert_array_equal(
                    result["values_dense"], np.arange(n) - source
                )
    with np.testing.assert_raises_regex(
        RuntimeError, "did not finish within max_iterations"
    ):
        bfs(graph, 0, max_iterations=1)
    assert list(bfs(graph, 0)["values"].items()) == [(0, 0), (68, 2), (69, 1)]
    copied = bfs(graph, 0, dense_output=True)["values_dense"]
    assert copied.dtype == np.int64
    np.testing.assert_array_equal(copied, np.where(np.isinf(expected), -1, expected))
    np.testing.assert_array_equal(first["values_dense"], expected)
    np.testing.assert_array_equal(sparse["values_dense"], expected)
    np.testing.assert_array_equal(dense["values_dense"], isolate)

    undirected = cpp.cpp_egmgpu_prepare_csr(
        row, np.array([69, 0], "i4"), None, devices, "pair", False
    )
    empty = cpp.cpp_egmgpu_prepare_csr(
        np.zeros(71, "i4"), np.empty(0, "i4"), None, devices, "empty", False
    )
    assert bfs(empty, 0, frontier_policy="dense")["payload_transfer_bytes"] == 0
    with patch.dict(os.environ, EGMGPU_BFS_DENSE_DIRECTION="pull"):
        assert bfs(empty, 0, frontier_policy="dense")["values"] == {0: 0}
        for result in (
            bfs(undirected, 0, frontier_policy="dense", dense_output=True),
            cpp.cpp_egmgpu_partitioned_bfs_serial(
                undirected, 0, frontier_policy="dense"
            ),
        ):
            np.testing.assert_array_equal(result["values_dense"], [0] + [-1] * 68 + [1])


def _check_levels(cpp):
    # Query the Linux CUDA driver independently of the BFS dispatch decision.
    import ctypes
    import tracemalloc

    driver = ctypes.CDLL("libcuda.so.1")
    device, cooperative = ctypes.c_int(), ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH
    if driver.cuDeviceGet(ctypes.byref(device), 0) or driver.cuDeviceGetAttribute(
        ctypes.byref(cooperative), 95, device
    ):
        raise RuntimeError("CUDA cooperative launch capability query failed")
    if not cooperative.value:
        print("SKIP cooperative BFS levels: device 0 lacks cooperative launch")
    for n in (3000, 4097, 65536):
        star = n == 65536
        row = np.minimum(np.arange(n + 1, dtype="i4"), n - 1)
        expected = np.arange(n, dtype="f8")
        if star:
            row[1:] = n - 2
            expected[1:-1], expected[-1] = 1, np.inf
        graph = cpp.cpp_egmgpu_prepare_csr(
            row,
            np.arange(1, row[-1] + 1, dtype="i4"),
            None,
            [0],
            f"levels{n}",
            True,
        )
        modes = ("0", "1") if cooperative.value and n >= 4096 else ("0",)
        for local in modes:
            with patch.dict(
                os.environ,
                EGGPU_BFS_LOCAL_LEVELS=local,
                EGGPU_BFS_PACK_OUTPUT="1",
                EGMGPU_BFS_PROFILE="0",
                EGMGPU_BFS_SPARSE_SCHEDULE="warp",
                EGMGPU_BFS_DENSE_DIRECTION="push",
            ):
                os.environ.pop("EGMGPU_BFS_EDGE_SCHEDULE", None)
                measure = n == 4097 and not tracemalloc.is_tracing()
                if measure:
                    tracemalloc.start()
                try:
                    result = cpp.cpp_egmgpu_partitioned_bfs(
                        graph,
                        0,
                        max_iterations=2 if star else 0,
                        frontier_policy="sparse" if n == 3000 else "adaptive",
                        dense_output=True,
                        public_fp64_output=True,
                    )
                    if measure:
                        # Even one empty Python dict per level would exceed this.
                        assert tracemalloc.get_traced_memory()[1] < n * sys.getsizeof(
                            {}
                        )
                finally:
                    if measure:
                        tracemalloc.stop()
            np.testing.assert_array_equal(result["values_dense"], expected)
            assert "frontier_trace" not in result
            assert result["iterations"] == (2 if star else n)
            assert result["sparse_rounds"] == (1 if star else n)
            assert result["dense_rounds"] == result["frontier_switches"] == int(star)
            assert result["bfs_gather_element_bytes"] == (1 if star else 8)
            if star:
                assert result["host_pinned_working_bytes"] == n + 8
            levels = result["bfs_local_sparse_levels"]
            batches = result["bfs_local_sparse_batches"]
            if local == "0":
                assert levels == batches == 0 and result["edge_schedule"] == "warp"
                assert result["control_transfer_bytes"] == result["iterations"] * 4
            else:
                assert levels == (1 if star else n)
                assert batches == (1 if star else 3)
                assert result["edge_schedule"] == (
                    "cooperative_then_warp" if star else "cooperative_thread"
                )


@patch.dict(os.environ)
def _native_checks(reuse):
    import cpp_easygraph as cpp

    from test_bfs_levels import check_overlap
    from test_bfs_levels import check_pull

    for option in (
        "PROFILE",
        "SERIAL_PROFILE",
        "EDGE_SCHEDULE",
        "SPARSE_SCHEDULE",
        "DENSE_DIRECTION",
        "OUTPUT_MODE",
        "RESULT_ASSEMBLY",
        "HOST_ASSEMBLY",
    ):
        os.environ.pop("EGMGPU_BFS_" + option, None)
    topology = cpp.cpp_egmgpu_probe_topology()
    assert topology["runtime_available"] and topology["device_count"] > 0, topology
    cases = [((0,), "none")]
    if topology["device_count"] >= 2:
        cases.append(((1, 0), "host_staging"))
        peers = topology["peer_access"]
        if peers[0][1] and peers[1][0]:
            cases.append(((1, 0), "peer_to_peer"))
    for devices, backend in cases:
        cpp.cpp_egmgpu_runtime_start(devices, backend)
        try:
            if len(devices) == 1:
                _check_serial(cpp, reuse)
            _check_exchange(cpp, devices, backend, reuse)
            if len(devices) == 1:
                _check_levels(cpp)
            elif backend == "host_staging":
                check_overlap(cpp, devices)
            if backend != "peer_to_peer":
                check_pull(cpp, devices)
        finally:
            cpp.cpp_egmgpu_runtime_shutdown()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for setting in ("0", "1"):
            subprocess.run(
                [sys.executable, __file__, setting],
                check=True,
                env=dict(os.environ, EGMGPU_BFS_PINNED_REUSE=setting),
            )
    else:
        _native_checks(sys.argv[1] == "1")
