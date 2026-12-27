"""Run the native worker/barrier code on CPU, recording only NCCL submissions."""

import shutil
import subprocess

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


_CUDA = r"""
#pragma once
#include <cassert>
#include <chrono>
#include <cstdlib>
using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaError_t = int;
enum {cudaSuccess, cudaErrorPeerAccessAlreadyEnabled, cudaStreamNonBlocking,
      cudaEventDisableTiming, cudaHostAllocPortable};
extern thread_local int device;
using Clock = std::chrono::steady_clock;
extern thread_local Clock::time_point published;
inline int cudaGetDevice(int* out) {
    assert(published == Clock::time_point::min());
    *out = device;
    return cudaSuccess;
}
inline const char* cudaGetErrorName(int) { return "test"; }
inline const char* cudaGetErrorString(int) { return "test"; }
struct cudaDeviceProp {
    char name[1];
    int totalGlobalMem, major, minor, multiProcessorCount, warpSize, unifiedAddressing;
};
#define UNUSED_CUDA(name) inline int name(...) { std::abort(); }
UNUSED_CUDA(cudaGetDeviceCount)
UNUSED_CUDA(cudaGetDeviceProperties)
UNUSED_CUDA(cudaDeviceGetPCIBusId)
UNUSED_CUDA(cudaDeviceCanAccessPeer)
UNUSED_CUDA(cudaSetDevice)
UNUSED_CUDA(cudaStreamCreateWithFlags)
UNUSED_CUDA(cudaStreamDestroy)
UNUSED_CUDA(cudaEventCreateWithFlags)
UNUSED_CUDA(cudaEventDestroy)
UNUSED_CUDA(cudaDeviceEnablePeerAccess)
UNUSED_CUDA(cudaGetLastError)
UNUSED_CUDA(cudaMemcpyPeerAsync)
UNUSED_CUDA(cudaHostAlloc)
UNUSED_CUDA(cudaFreeHost)
"""

_NCCL = r"""
#include <atomic>
using ncclComm_t = const int*;
using ncclResult_t = int;
enum ncclDataType_t {ncclInt32, ncclInt64, ncclFloat32, ncclFloat64};
enum ncclRedOp_t {ncclSum, ncclMin, ncclMax};
enum {ncclSuccess};
extern std::atomic<int> calls;
extern thread_local double* buffer;
extern thread_local int broadcasts;
inline int ncclCommInitAll(ncclComm_t* comm, int count, const int* devices) {
    static const int order[] = {1, 0};
    assert(count == 2);
    for (int i = 0; i < count; ++i) {
        assert(devices[i] == order[i]);
        comm[i] = &order[i];
    }
    return ncclSuccess;
}
inline int ncclCommAbort(ncclComm_t) { return ncclSuccess; }
inline int ncclCommDestroy(ncclComm_t) { return ncclSuccess; }
inline const char* ncclGetErrorString(int) { return "test"; }
inline int record() { ++calls; return ncclSuccess; }
inline int ncclGroupStart() { assert(published != Clock::time_point::min()); return record(); }
inline int ncclGroupEnd() { return record(); }
inline int ncclBroadcast(const void* src, void* dst, std::size_t n, ncclDataType_t type,
                         int root, ncclComm_t comm, cudaStream_t) {
    assert(*comm == device && root == broadcasts++ && type == ncclFloat64);
    assert(src == dst && dst == buffer + 2 * root && n == (root ? 1u : 2u));
    return record();
}
inline int ncclAllReduce(const void* src, void* dst, std::size_t n, ncclDataType_t type,
                         ncclRedOp_t op, ncclComm_t comm, cudaStream_t) {
    assert(*comm == device && src == dst && n == 1 && type == ncclFloat64 && op == ncclSum);
    return record();
}
inline int ncclAllGather(...) { assert(published != Clock::time_point::min()); return record(); }
inline int ncclSend(const void* src, std::size_t n, ncclDataType_t, int peer,
                    ncclComm_t comm, cudaStream_t) {
    assert(*comm == 1 && peer == 1 && n == 1 && src == buffer + 2);
    return record();
}
inline int ncclRecv(void* dst, std::size_t n, ncclDataType_t, int peer,
                    ncclComm_t comm, cudaStream_t) {
    assert(*comm == 0 && peer == 0 && n == 1 && dst == buffer + 1);
    return record();
}
"""

_GANG = r"""
#include "collective_transport.h"
#include "cooperative_barrier.h"
#include "native_runtime.h"
#include <new>
using namespace gpu_easygraph::runtime;

thread_local int device = 0, broadcasts = 0;
thread_local double* buffer;
thread_local Clock::time_point published = Clock::time_point::min();

#ifndef EGMGPU_HAS_NCCL
int main() {
    assert(!CollectiveContext::compiled());
    try {
        CollectiveContext ctx(DeviceGroup({0, 1}, CommunicationBackend::Nccl));
        assert(false);
    } catch (const std::runtime_error&) {}
}
#else
thread_local bool deny_new = false;
std::atomic<int> calls{0};
void* operator new(std::size_t n) {
    if (deny_new) {
        deny_new = false;
        throw std::bad_alloc();
    }
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }

int main() {
    const std::vector<int> ids{1, 0};
    auto manager = RuntimeManager::create_for_testing(
        NativeRuntime::create_for_testing(ids, [](int id) { device = id; }));
    CollectiveContext ctx(DeviceGroup(ids, CommunicationBackend::Nccl), ids);
    const auto layout = variable_gather_layout({2, 1});
    auto bad = layout;
    bad.offsets[1] = 1;
    SparseHaloLayout idle;
    idle.ranks.resize(2);
    const std::vector<std::size_t> none{0, 0, 0}, one{0, 1, 1};
    const std::vector<int> empty, source{0}, destination{1};
    const auto sparse = sparse_halo_layout({2, 1}, {2, 2},
        {{&none, &empty, &empty}, {&one, &source, &destination}});
    auto malformed = sparse;
    malformed.ranks[1].receives[0].destination = 2;  // outside local storage
    enum Case { Allocation, Prefix, Sparse, Gather, Reduce, Valid };
    for (auto test : {Allocation, Prefix, Sparse, Gather, Reduce, Valid}) {
        CooperativeBarrier barrier(2);
        auto worker = [&](int id) {
            run_cooperative_rank(barrier, [&] {
                double values[4] = {};
                buffer = values;
                const CollectiveContext::Publication ready{&barrier, &published};
                const auto f64 = CollectiveDataType::Float64;
                if (test == Allocation && id == 1) {
                    // Interrupt one producer while its peer has a ready prefix.
                    deny_new = true;
                    ctx.cooperative_all_gather_variable_f64(id, values,
                        variable_gather_layout(layout.counts), nullptr, ready);
                } else if (test == Sparse) {
                    ctx.cooperative_exchange_sparse_halo_f64(
                        id, values + 2, values, malformed, nullptr, ready);
                } else if (test == Gather) {
                    ctx.cooperative_all_gather(id, values, values, 1,
                        id ? static_cast<CollectiveDataType>(99) : f64, nullptr, ready);
                } else if (test == Reduce) {
                    ctx.cooperative_all_reduce(id, values, values, 1, f64,
                        id ? static_cast<CollectiveReduce>(99) : CollectiveReduce::Sum,
                        nullptr, ready);
                } else {
                    // Even rechecking a prepared prefix must not allocate.
                    deny_new = test == Valid;
                    ctx.cooperative_all_gather_variable_f64(id, values,
                        test == Prefix && id ? bad : layout, nullptr, ready);
                    assert(broadcasts == 2);
                    published = Clock::time_point::min();
                    ctx.cooperative_all_gather(
                        id, values + (id ? 0 : 2), values, 2, f64, nullptr, ready);
                    published = Clock::time_point::min();
                    ctx.cooperative_all_reduce(id, values, values, 1, f64, CollectiveReduce::Sum,
                                               nullptr, {&barrier, nullptr});
                    ctx.cooperative_exchange_sparse_halo_f64(
                        id, values + 2, values, sparse, nullptr, ready);
                    published = Clock::time_point::min();
                    ctx.cooperative_exchange_sparse_halo_f64(
                        id, nullptr, nullptr, idle, nullptr, ready);
                    assert(published != Clock::time_point::min() && barrier.generation() == 5);
                }
                deny_new = false;
                barrier.arrive_and_wait();
            });
        };
        try {
            manager->execute_gang(ids, {worker, worker});
            // Per rank: two broadcasts, gather, sum, send or receive, two group pairs.
            assert(test == Valid && calls == 2 * (2 + 1 + 1 + 1 + 4));
        } catch (const std::bad_alloc&) {
            assert(test == Allocation && barrier.generation() == 0 && calls == 0);
        } catch (const std::invalid_argument&) {
            assert(test != Allocation && test != Valid && barrier.generation() == 0 && calls == 0);
        }
    }
    double x = 1;
    const int before = calls;
    ctx.all_reduce(0, &x, &x, 1, CollectiveDataType::Float64, CollectiveReduce::Sum, nullptr);
    assert(calls == before + 1);
}
#endif
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="Requires a C++ compiler")
@pytest.mark.parametrize(
    "nccl", [False, True], ids=["without-nccl", "record-submissions"]
)
def test_gang_checks_every_rank_before_submission(nccl):
    runtime = Path(__file__).resolve().parents[2] / "gpu_easygraph" / "runtime"
    with TemporaryDirectory() as build:
        tmp = Path(build)
        (tmp / "cuda_runtime_api.h").write_text(_CUDA)
        compile_cmd = ["c++", "-std=c++11", "-pthread", "-I", build, "-I", str(runtime)]
        sources = ["collective_transport", "device_topology", "runtime_types"]
        if nccl:
            (tmp / "nccl.h").write_text(_NCCL)
            compile_cmd.append("-DEGMGPU_HAS_NCCL=1")
            sources += [
                "native_runtime",
                "device_worker",
                "cooperative_barrier",
                "gang_completion",
            ]
        compile_cmd.extend(str(runtime / f"{name}.cpp") for name in sources)
        subprocess.run(
            compile_cmd + ["-x", "c++", "-", "-o", "gang"],
            input=_GANG,
            text=True,
            cwd=tmp,
            check=True,
            timeout=120,
        )
        subprocess.run([str(tmp / "gang")], cwd=tmp, check=True, timeout=10)
