#pragma once
// Copy an ordinary contiguous CPU column into a new CuPy-owned device
// array. The Python allocator still owns limits and reuse. A CuPy stream
// belongs to the calling device. Never use a thread-local default stream
// from a different worker.
#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

namespace easygraph_cupy {
namespace py = pybind11;
namespace {
inline void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
#include <runtime/compact_transfer.h>

inline py::object upload(const py::array& column) {
    if (column.ndim() != 1 ||
        !(column.flags() & py::array::c_style) ||
        (column.dtype().kind() != 'i' && column.dtype().kind() != 'f' &&
         column.dtype().kind() != 'u' && column.dtype().kind() != 'b') ||
        !column.attr("flags").attr("aligned").cast<bool>() ||
        !column.dtype().attr("isnative").cast<bool>() || column.itemsize() > 8 ||
        column.nbytes() < (128 << 10))
        return py::none();
    auto cp = py::module_::import("cupy");
    auto cuda = cp.attr("cuda");
    auto runtime = cuda.attr("runtime");
    if (!py::hasattr(runtime, "is_hip") || runtime.attr("is_hip").cast<bool>())
        return py::none();
    auto active = cuda.attr("get_current_stream")();
    auto stream = reinterpret_cast<cudaStream_t>(active.attr("ptr").cast<std::uintptr_t>());
    if (stream == cudaStreamPerThread || !py::hasattr(active, "is_capturing") ||
        active.attr("is_capturing")().cast<bool>())
        return py::none();
    int device = -1;
    check(cudaGetDevice(&device));
    // Keep a view alive on the exporter across the GIL release.
    auto input = column.request();
    auto output = cp.attr("empty")(column.size(), column.dtype());
    if (!py::isinstance(output, cp.attr("ndarray")) ||
        output.attr("ndim").cast<int>() != 1 ||
        output.attr("nbytes").cast<py::ssize_t>() != column.nbytes() ||
        !output.attr("flags").attr("c_contiguous").cast<bool>() ||
        output.attr("device").attr("id").cast<int>() != device)
        throw py::value_error("Unexpected CuPy output geometry");
    auto ptr = reinterpret_cast<void*>(output.attr("data").attr("ptr").cast<std::uintptr_t>());
    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, ptr));
    if (attributes.device != device || attributes.type != cudaMemoryTypeDevice ||
        attributes.devicePointer != ptr)
        return py::none();
    // CuPy owns the staging area as well. Reuse it on later transfers,
    // releasing the view only after every worker and DMA event finishes.
    py::object pinned;
    py::buffer_info staging;
    constexpr auto capacity = static_cast<py::ssize_t>(transfer_capacity);
    if (column.nbytes() >= (32 << 20)) {
        try {
            pinned = cuda.attr("alloc_pinned_memory")(capacity);
        } catch (py::error_already_set& error) {
            // Only a host pinning failure is optional. Device-pool
            // limits on the output and user allocator errors still apply.
            if (!error.matches(PyExc_MemoryError) &&
                !(error.matches(runtime.attr("CUDARuntimeError")) &&
                  error.value().attr("status").cast<int>() == cudaErrorMemoryAllocation))
                throw;
        }
    }
    if (pinned) {
        if (!PyObject_CheckBuffer(pinned.ptr())) return py::none();
        staging = py::reinterpret_borrow<py::buffer>(pinned).request(true);
        if (staging.itemsize != 1 || staging.ndim != 1 || staging.strides[0] != 1 ||
            staging.size < capacity || !staging.ptr)
            return py::none();
        cudaPointerAttributes attrs{};
        check(cudaPointerGetAttributes(&attrs, staging.ptr));
        const auto a = reinterpret_cast<std::uintptr_t>(input.ptr);
        const auto b = reinterpret_cast<std::uintptr_t>(staging.ptr);
        if ((a <= b ? b - a < static_cast<std::size_t>(column.nbytes())
                    : a - b < transfer_capacity) ||
            attrs.type != cudaMemoryTypeHost || attrs.hostPointer != staging.ptr)
            return py::none();
    }
    const Segment job{ptr, input.ptr, static_cast<std::size_t>(column.nbytes())};
    {
        py::gil_scoped_release unlock;
        if (staging.ptr) {
            transfer(device, stream, &job, 1, staging.ptr);
        } else {
            check(cudaMemcpyAsync(ptr, job.src, job.bytes, cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
        }
    }
    return output;
}
}  // namespace
}  // namespace easygraph_cupy
