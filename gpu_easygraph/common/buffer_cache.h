#pragma once

#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>

#include <cuda_runtime.h>

#include "err.h"

namespace gpu_easygraph {

class PersistentDeviceBuffer {
public:
    PersistentDeviceBuffer() = default;
    PersistentDeviceBuffer(const PersistentDeviceBuffer&) = delete;
    PersistentDeviceBuffer& operator=(const PersistentDeviceBuffer&) = delete;
    ~PersistentDeviceBuffer() { reset(); }

    int ensure_bytes(std::size_t bytes) {
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess) return EG_GPU_DEVICE_ERR;
        // A thread may switch CUDA devices between two native calls.
        if (device != device_id_) {
            reset();
            device_id_ = device;
        }
        if (bytes <= capacity_bytes_) return EG_GPU_SUCC;
        void* new_ptr = nullptr;
        cudaError_t ret = cudaMalloc(&new_ptr, bytes);
        if (ret != cudaSuccess) {
            if (ret == cudaErrorMemoryAllocation) return EG_GPU_FAILED_TO_ALLOCATE_DEVICE_MEM;
            return EG_GPU_DEVICE_ERR;
        }
        if (ptr_ != nullptr) cudaFree(ptr_);
        ptr_ = new_ptr;
        capacity_bytes_ = bytes;
        return EG_GPU_SUCC;
    }

    template <typename T>
    T* as() const {
        return reinterpret_cast<T*>(ptr_);
    }

    void* data() const { return ptr_; }

    std::size_t capacity_bytes() const { return capacity_bytes_; }

    void reset() {
        if (ptr_ != nullptr) {
            int current = -1;
            const bool changed = device_id_ >= 0 && cudaGetDevice(&current) == cudaSuccess &&
                                 current != device_id_ && cudaSetDevice(device_id_) == cudaSuccess;
            cudaFree(ptr_);
            if (changed) (void)cudaSetDevice(current);
            ptr_ = nullptr;
        }
        capacity_bytes_ = 0;
        device_id_ = -1;
    }

private:
    int device_id_ = -1;
    void* ptr_ = nullptr;
    std::size_t capacity_bytes_ = 0;
};

// CUDA events, like scratch allocations, belong to the recording device.
class KernelEvents {
public:
    cudaEvent_t start_event = nullptr, stop_event = nullptr;
    KernelEvents() = default;
    KernelEvents(const KernelEvents&) = delete;
    KernelEvents& operator=(const KernelEvents&) = delete;
    ~KernelEvents() { clear(); }

    cudaError_t prepare() {
        int current = -1;
        auto status = cudaGetDevice(&current);
        if (status != cudaSuccess) return status;
        if (device_ == current && start_event && stop_event) return cudaSuccess;
        clear();
        device_ = current;
        status = cudaEventCreate(&start_event);
        if (status == cudaSuccess) status = cudaEventCreate(&stop_event);
        return status;
    }

private:
    int device_ = -1;
    void clear() {
        if (start_event) (void)cudaEventDestroy(start_event);
        if (stop_event) (void)cudaEventDestroy(stop_event);
        start_event = stop_event = nullptr;
    }
};

class PersistentPinnedBuffer {
public:
    PersistentPinnedBuffer() = default;
    PersistentPinnedBuffer(const PersistentPinnedBuffer&) = delete;
    PersistentPinnedBuffer& operator=(const PersistentPinnedBuffer&) = delete;
    ~PersistentPinnedBuffer() { reset(); }

    int ensure_bytes(std::size_t bytes) {
        if (bytes <= capacity_bytes_) return EG_GPU_SUCC;
        void* new_ptr = nullptr;
        cudaError_t ret = cudaMallocHost(&new_ptr, bytes);
        if (ret != cudaSuccess) {
            if (ret == cudaErrorMemoryAllocation) return EG_GPU_FAILED_TO_ALLOCATE_HOST_MEM;
            return EG_GPU_DEVICE_ERR;
        }
        if (ptr_ != nullptr) cudaFreeHost(ptr_);
        ptr_ = new_ptr;
        capacity_bytes_ = bytes;
        return EG_GPU_SUCC;
    }

    template <typename T>
    T* as() const {
        return reinterpret_cast<T*>(ptr_);
    }

    void* data() const { return ptr_; }

    std::size_t capacity_bytes() const { return capacity_bytes_; }

    void reset() {
        if (ptr_ != nullptr) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
        capacity_bytes_ = 0;
    }

private:
    void* ptr_ = nullptr;
    std::size_t capacity_bytes_ = 0;
};

template <typename T>
inline T* stage_to_pinned_or_null(
    const T* src,
    std::size_t count,
    PersistentPinnedBuffer& buf
) {
    if (src == nullptr || count == 0) return nullptr;
    int rc = buf.ensure_bytes(sizeof(T) * count);
    if (rc != EG_GPU_SUCC) return nullptr;
    T* dst = buf.as<T>();
    std::memcpy(dst, src, sizeof(T) * count);
    return dst;
}

inline bool gpu_host_register_enabled() {
    // Multiple GPU workers can enter on the first upload. Local static
    // initialization publishes one complete setting to all of them.
    static const bool enabled = []() {
        const char* v = std::getenv("EASYGRAPH_GPU_HOST_REGISTER");
        if (!v) return true;
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return s == "1" || s == "TRUE" || s == "ON" || s == "YES";
    }();
    return enabled;
}

inline std::size_t gpu_host_register_min_bytes() {
    static const std::size_t bytes = []() -> std::size_t {
        const char* v = std::getenv("EASYGRAPH_GPU_HOST_REGISTER_MIN_BYTES");
        if (v) {
            const unsigned long long parsed = std::strtoull(v, nullptr, 10);
            if (parsed > 0ULL) return static_cast<std::size_t>(parsed);
        }
        return std::size_t(1) << 20;
    }();
    return bytes;
}

template <typename T>
inline const T* prepare_h2d_source(
    const T* src,
    std::size_t count,
    PersistentPinnedBuffer& staging,
    bool* used_host_register
) {
    if (used_host_register != nullptr) *used_host_register = false;
    if (src == nullptr || count == 0) return nullptr;
    const std::size_t bytes = sizeof(T) * count;

    if (gpu_host_register_enabled() && bytes >= gpu_host_register_min_bytes()) {
        cudaError_t reg = cudaHostRegister((void*)src, bytes, cudaHostRegisterPortable);
        if (reg == cudaSuccess) {
            if (used_host_register != nullptr) *used_host_register = true;
            return src;
        }
        if (reg == cudaErrorHostMemoryAlreadyRegistered) {
            // We do not own this registration, so do not unregister later.
            (void)cudaGetLastError();
            return src;
        }
        (void)cudaGetLastError();
    }

    int rc = staging.ensure_bytes(bytes);
    if (rc == EG_GPU_SUCC) {
        T* dst = staging.as<T>();
        std::memcpy(dst, src, bytes);
        return dst;
    }
    return src;
}

template <typename T>
inline void release_h2d_source(const T* ptr, bool used_host_register) {
    if (!used_host_register || ptr == nullptr) return;
    (void)cudaHostUnregister((void*)ptr);
}

} // namespace gpu_easygraph
