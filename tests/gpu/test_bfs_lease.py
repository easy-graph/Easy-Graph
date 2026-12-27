"""Pinned BFS fault checks for a separate Linux CUDA test build.

cpp_easygraph links cudart statically. Build a test-only object in the build
directory and append the following flags to CMAKE_MODULE_LINKER_FLAGS.

    python tests/gpu/test_bfs_lease.py --shim | c++ -I"$CUDA_HOME/include" -fPIC -x c++ -c - -o build/lease.o
    $PWD/build/lease.o -Wl,--wrap=cudaHostAlloc,--wrap=cudaFreeHost,--wrap=cudaMemcpyAsync,--wrap=cudaStreamSynchronize

Run this file directly with the resulting module on PYTHONPATH. Do not ship it.
"""

import ctypes
import os
import sys

from unittest.mock import patch

import numpy as np


_SHIM = r"""
#include <cuda_runtime_api.h>
#include <cstddef>
#include <string>

// One caller and one fixed worker. Read the events only after worker completion.
static std::string events;
static int fault = -2;  // Disabled until the test arms this module.
static cudaStream_t pending;
extern "C" {
__attribute__((visibility("default"))) const char* bfs_lease_probe(int next) {
    static std::string previous;
    previous.swap(events);
    events.clear();
    fault = next;
    return previous.c_str();
}
decltype(cudaHostAlloc) __real_cudaHostAlloc;
decltype(cudaFreeHost) __real_cudaFreeHost;
decltype(cudaMemcpyAsync) __real_cudaMemcpyAsync;
decltype(cudaStreamSynchronize) __real_cudaStreamSynchronize;

cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned flags) {
    if (fault > 0 && !--fault) {
        events += '!';
        return cudaErrorMemoryAllocation;
    }
    const auto status = __real_cudaHostAlloc(p, n, flags);
    if (fault != -2 && status == cudaSuccess) events += 'A';
    return status;
}
cudaError_t __wrap_cudaFreeHost(void* p) {
    const auto status = __real_cudaFreeHost(p);
    if (fault != -2 && status == cudaSuccess) events += 'F';
    return status;
}
cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n,
                                   cudaMemcpyKind kind, cudaStream_t stream) {
    const auto status = __real_cudaMemcpyAsync(dst, src, n, kind, stream);
    if (fault == -1 && status == cudaSuccess && kind == cudaMemcpyDeviceToHost) {
        fault = 0;
        pending = stream;
        events += 'C';
        return cudaErrorInvalidValue;  // The copy was already submitted.
    }
    return status;
}
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const auto status = __real_cudaStreamSynchronize(stream);
    if (pending && pending == stream && status == cudaSuccess) {
        pending = nullptr;
        events += 'S';
    }
    return status;
}
}
"""


def _check(cpp, probe, reuse, serial):
    devices = [0, 1] if serial else [0]  # Serial uses two virtual owners on GPU 0.

    def chain(n):
        return cpp.cpp_egmgpu_prepare_csr(
            np.minimum(np.arange(n + 1, dtype="i4"), n - 1),
            np.arange(1, n, dtype="i4"),
            None,
            devices,
            f"chain{n}",
            True,
        )

    def run(graph, source=0):
        if serial:
            return cpp.cpp_egmgpu_partitioned_bfs_serial(graph, source)["values_dense"]
        return cpp.cpp_egmgpu_partitioned_bfs(graph, source, dense_output=True)[
            "values_dense"
        ]

    small, large = chain(8), chain(16)
    allocated = b"AA" * len(devices)  # Counters and output per owner.
    freed = b"FF" * len(devices)
    cold = allocated + (b"" if reuse else freed)
    cpp.cpp_egmgpu_runtime_start([0], "none")
    try:
        probe(2)
        with np.testing.assert_raises_regex(RuntimeError, "cudaHostAlloc"):
            run(small)
        assert probe(0) == b"A!F"
        old = run(small)
        assert probe(len(devices) if reuse else 2) == cold
        with np.testing.assert_raises_regex(RuntimeError, "cudaHostAlloc"):
            run(large)
        growth = probe(0)
        assert b"!" in growth
        assert growth.count(b"F") == growth.count(b"A") + (
            len(allocated) if reuse else 0
        )
        np.testing.assert_array_equal(run(large), np.arange(16))
        assert probe(-1) == cold
        with np.testing.assert_raises_regex(
            RuntimeError, "layer count|next frontier count"
        ):
            run(large)
        cpp.cpp_egmgpu_runtime_ping()  # Drop the failed task's last captured references.
        assert probe(0) == (b"CS" if reuse else allocated + b"CS" + freed)
        np.testing.assert_array_equal(run(large, 1), np.arange(16) - 1)
        np.testing.assert_array_equal(old, np.arange(8))
        assert probe(0) == (b"" if reuse else cold)
    finally:
        cpp.cpp_egmgpu_runtime_shutdown()
    assert probe(-2) == (freed if reuse else b"")


if __name__ == "__main__":
    if sys.argv[1:] == ["--shim"]:
        print(_SHIM)
    else:
        import cpp_easygraph as cpp

        probe = ctypes.CDLL(cpp.__file__).bfs_lease_probe
        probe.restype = ctypes.c_char_p
        for reuse in (False, True):
            with patch.dict(os.environ, EGMGPU_BFS_PINNED_REUSE=str(int(reuse))):
                for serial in (False, True):
                    _check(cpp, probe, reuse, serial)
