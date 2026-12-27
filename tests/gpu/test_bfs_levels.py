"""BFS host faults under pytest and native cases for test_partitionbfs.py."""

import os
import subprocess

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import sleep
from unittest.mock import patch

import numpy as np


def test_bfs_host_guards(tmp_path):
    root = Path(__file__).resolve().parents[2]
    runtime = root / "gpu_easygraph" / "runtime"
    (tmp_path / "cuda_runtime_api.h").write_text(_CUDA)
    source = tmp_path / "guards.cpp"
    source.write_text(_GUARDS)
    compiler = os.environ.get("CXX", "cl" if os.name == "nt" else "c++")
    binary = tmp_path / ("guards.exe" if os.name == "nt" else "guards")
    if Path(compiler).stem.lower() in ("cl", "clang-cl"):
        flags = ["/EHsc", f"/I{root}", f"/I{runtime}", f"/I{tmp_path}", f"/Fe{binary}"]
    else:
        flags = [
            "-std=c++11",
            "-pthread",
            "-I",
            root,
            "-I",
            runtime,
            "-I",
            tmp_path,
            "-o",
            binary,
        ]
    subprocess.run(
        [
            compiler,
            *flags,
            source,
            runtime / "partitioned_bfs_plan.cpp",
            runtime / "runtime_types.cpp",
        ],
        cwd=tmp_path,
        check=True,
    )
    for reuse in ("0", "1"):
        subprocess.run(
            [binary],
            cwd=tmp_path,
            check=True,
            env=dict(os.environ, EGMGPU_BFS_PINNED_REUSE=reuse),
        )


_CUDA = r"""
#pragma once
#include <cassert>
#include <cstdlib>
#include <map>
#include <set>
using cudaStream_t = int*;
using cudaEvent_t = void*;
using cudaError_t = int;
enum { cudaSuccess, cudaStreamNonBlocking, cudaEventDisableTiming,
       cudaHostAllocPortable, cudaErrorPeerAccessAlreadyEnabled };
const char* cudaGetErrorName(int) { return "fault"; }
const char* cudaGetErrorString(int) { return "fault"; }
int cudaGetDevice(int* d) { *d = 0; return 0; }
int cudaDeviceEnablePeerAccess(int, int) { return 0; }
int cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t) { return 0; }
int cudaEventCreateWithFlags(void**, int) { return 0; }
int cudaEventDestroy(void*) { return 0; }
int cudaStreamCreateWithFlags(int** s, int) { *s = new int; return 0; }
int cudaStreamDestroy(int* s) { delete s; return 0; }

// No kernels or device data. Track each real host buffer and deferred copy.
std::set<int*> pending;
std::map<void*, size_t> live;
int fail_at, error;
bool fail_free;
int cudaHostAlloc(void** p, size_t n, int) {
    if (fail_at && !--fail_at) { fail_free = true; return 1; }
    *p = ::operator new(n);
    live[*p] = n;
    return 0;
}
int cudaFreeHost(void* p) {
    assert(pending.empty() && live.erase(p) == 1);
    ::operator delete(p);
    // Simulate an error reported on release while unwinding an earlier failure.
    if (fail_free) { fail_free = false; return 1; }
    return 0;
}
int cudaMemcpyAsync(void* p, int* stream) {
    assert(live.count(p) && pending.insert(stream).second);
    return error;
}
int cudaStreamSynchronize(int* s) { pending.erase(s); return 0; }
int cudaGetLastError() { assert(pending.empty()); return error = 0; }
"""


_GUARDS = r"""
#include "collective_transport.cpp"
#include "partitioned_bfs_plan.h"
#include <chrono>
#include <mutex>
#include <thread>
using namespace gpu_easygraph::runtime;
using SteadyClock = std::chrono::steady_clock;
double elapsed_seconds(SteadyClock::time_point, SteadyClock::time_point) { return 0; }
namespace py { struct gil_scoped_release {}; using dict = std::map<std::string, double>; }
struct BfsPinnedHostState;
using SharedBfsExecution = BfsPinnedHostState;
bool bfs_worker_profile_enabled = true;
#ifdef __linux__
#include <sched.h>
#else
int sched_getcpu() { return 0; }
#endif
namespace gpu_easygraph { namespace runtime {
bool DeviceTopology::can_access_peer(int, int) const { return false; }
struct GpuLocalPinnedAllocationInfo { int logical_device, allocation_cpu; };
std::shared_ptr<PinnedHostBuffer> make_gpu_local_pinned_host_buffer(
    size_t, int, GpuLocalPinnedAllocationInfo*) { std::abort(); }
struct Session {
    std::shared_ptr<void> state;
    template<class Create>
    std::shared_ptr<void> acquire_resident_resource(std::string, Create create, bool* hit) {
        *hit = bool(state);
        if (!state) state = create();
        return state;
    }
};
Session& runtime_manager() { static Session session; return session; }
}}
#include "cpp_easygraph/runtime/egmgpu_bfs_serial.inc"

int main() {
    BfsHostPartition one_way{};
    one_way.owned_vertex_count = 2;
    one_way.local_to_global = std::vector<std::uint64_t>{0,1};
    one_way.owners = std::vector<int>{0,0};
    one_way.offsets = std::vector<int>{0,1,1};
    one_way.indices = std::vector<int>{1};
    const auto single = build_partitioned_bfs_plan({one_way}, 2);
    assert((partitioned_bfs_reference(single, 0) == std::vector<std::int64_t>{0,1}));

    // Noncontiguous owners. Row 2 lists its loop before the remote edge.
    BfsHostPartition a{}, b{};
    a.partition_id = a.device_id = 0;
    b.partition_id = b.device_id = 1;
    a.owned_vertex_count = 2;
    b.owned_vertex_count = 1;
    a.local_to_global = std::vector<std::uint64_t>{0,2,1};
    b.local_to_global = std::vector<std::uint64_t>{1,0,2};
    a.owners = std::vector<int>{0,0,1};
    b.owners = std::vector<int>{1,0,0};
    a.offsets = std::vector<int>{0,1,3};
    a.indices = std::vector<int>{2,1,2};
    b.offsets = std::vector<int>{0,2};
    b.indices = std::vector<int>{1,2};
    const auto plan = build_partitioned_bfs_plan({a,b}, 3);
    require_bfs_reverse_edges(plan);
    b.indices = std::vector<int>{0,2};
    const auto asymmetric = build_partitioned_bfs_plan({a,b}, 3);
    for (auto graph : {&single, &asymmetric}) {
        try { require_bfs_reverse_edges(*graph); assert(false); }
        catch (const std::invalid_argument&) {}
    }

    const bool reuse = *std::getenv("EGMGPU_BFS_PINNED_REUSE") == '1';
    auto query = [&](int width, bool fail_copy) {
        BfsPinnedLease lease("lanes", plan, true, false, false, -1, width);
        size_t bytes = 0;
        for (auto& p : live) bytes += p.second;
        // Two count blocks of three ints, three routed IDs and three results.
        assert(bytes == 36 + 3 * width && live.size() == 6);
        SharedBfsExecution shared;
        shared.host_counts = lease.state->host_counts;
        shared.host_payloads = lease.state->host_payloads;
        shared.output_buffers = lease.state->output_buffers;
        BfsWorkerScope worker(false);
        const auto& s = worker.streams;
        cudaMemcpyAsync(shared.host_counts[0]->data(), s.compute());
        cudaMemcpyAsync(shared.host_payloads[1]->data(), s.pack());
        error = fail_copy;
        check_cuda(cudaMemcpyAsync(shared.output_buffers[1]->data(), s.transfer()), "copy");
        for (auto stream : {s.compute(), s.pack(), s.transfer()}) cudaStreamSynchronize(stream);
        worker.finished = true;
        // The caller still needs the output after the worker is done.
        std::thread contender([&] {
            if (reuse) {
                auto cached = std::static_pointer_cast<BfsPinnedHostState>(runtime_manager().state);
                assert(!cached->lease_mutex.try_lock());
            } else {
                BfsPinnedLease other("lanes", plan, true, false, false, -1, width);
                assert(other.state->output_buffers[1] != shared.output_buffers[1]);
            }
        });
        contender.join();
        lease.finish(shared);
        assert(live.size() == (reuse ? 6 : 0));
    };
    for (int width : {1, 8}) {  // cold allocation, then growth on reuse
        fail_at = 2;
        try { query(width, false); assert(false); }
        catch (const std::runtime_error& e) { assert(std::string(e.what()).find("cudaHostAlloc") == 0); }
        assert(!fail_free && live.empty());
        query(width, false);
        try { query(width, true); assert(false); }
        catch (const std::runtime_error& e) { assert(std::string(e.what()).find("copy failed") == 0); }
        assert(!error && pending.empty() && bfs_worker_profile_enabled);
        assert(live.size() == (reuse ? 6 : 0));
        query(width, false);
    }
    runtime_manager().state.reset();
    assert(live.empty());
}
"""


def check_pull(cpp, devices):
    def graph(rows, columns):
        return cpp.cpp_egmgpu_prepare_csr(
            np.array(rows, "i4"),
            np.array(columns, "i4"),
            None,
            devices,
            f"reverse{len(rows)}",
            False,
        )

    # Warm both push plans first. A cached push must never authorize pull.
    one_way = graph([0, 1, 1], [1])
    # Row 2 mixes a halo (0) and a local vertex (3) in global order.
    symmetric = graph([0, 1, 1, 3, 4], [2, 0, 3, 2])
    for run, options in (
        (cpp.cpp_egmgpu_partitioned_bfs, {"dense_output": True}),
        (cpp.cpp_egmgpu_partitioned_bfs_serial, {}),
    ):
        with patch.dict(os.environ, EGMGPU_BFS_DENSE_DIRECTION="push"):
            result = run(one_way, 0, frontier_policy="dense", **options)
            np.testing.assert_array_equal(result["values_dense"], [0, 1])
            assert "frontier_trace" not in result
        with patch.dict(os.environ, EGMGPU_BFS_DENSE_DIRECTION="pull"):
            with np.testing.assert_raises_regex(ValueError, "missing reverse edge"):
                run(one_way, 0, frontier_policy="dense", **options)
            for source in (0, 3):
                result = run(symmetric, source, frontier_policy="dense", **options)
                assert result["dense_direction"] == "pull"
                expected = [0, -1, 1, 2] if source == 0 else [2, -1, 1, 0]
                np.testing.assert_array_equal(result["values_dense"], expected)
            assert result["host_plan_cache_hit"]
        with patch.dict(
            os.environ, EGMGPU_BFS_DENSE_DIRECTION="push", EGMGPU_BFS_PROFILE="1"
        ):
            result = run(one_way, 0, frontier_policy="dense", **options)
            assert [d["active_vertices"] for d in result["frontier_trace"]] == [1, 1]
            assert result["dense_rounds"] == 2
            assert result["sparse_rounds"] == result["frontier_switches"] == 0


def check_overlap(cpp, devices):
    # A long unbatched chain keeps each independent worker observable.
    n = 4097
    lanes = [
        cpp.cpp_egmgpu_prepare_csr(
            np.minimum(np.arange(n + 1, dtype="i4"), n - 1),
            np.arange(1, n, dtype="i4"),
            None,
            [d],
            f"overlap{d}",
            True,
        )
        for d in devices
    ]
    start = Barrier(2)

    def query(graph, source):
        start.wait()
        return cpp.cpp_egmgpu_partitioned_bfs(
            graph, source, frontier_policy="sparse", dense_output=True
        )["values_dense"]

    with patch.dict(os.environ, EGMGPU_BFS_PROFILE="0"), ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(query, graph, i) for i, graph in enumerate(lanes)]
        previous = None
        while not any(job.done() for job in jobs):
            workers = cpp.cpp_egmgpu_runtime_status()["workers"]
            # Status samples the workers one at a time. Require both active
            # twice with no intervening completion to rule out a handoff.
            active = tuple(w["completed_tasks"] for w in workers if w["active"])
            if len(active) == 2 and active == previous:
                break
            previous = active
            sleep(0.001)
        else:
            for job in jobs:
                job.result()
            raise AssertionError("No overlap observed on disjoint BFS workers")
        for i, job in enumerate(jobs):
            np.testing.assert_array_equal(job.result(), np.arange(n) - i)
