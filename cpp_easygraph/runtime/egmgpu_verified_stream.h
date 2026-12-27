#pragma once

#include "egmgpu_sha256.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <cstring>
#include <future>
#include <istream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

namespace easygraph {
namespace egmgpu {

// Publish complete elements in byte order. A nonzero capacity lets the
// reader recycle a fixed buffer once the worker has passed each block.
class PrefixDigest {
    using Clock = std::chrono::steady_clock;
    Sha256 hash_;
    std::mutex mutex_;
    std::condition_variable ready_;
    const unsigned char* address_ = nullptr;
    const std::size_t capacity_;
    std::size_t published_ = 0, consumed_ = 0;
    std::exception_ptr failure_;
    bool stop_ = false;
    double work_ = 0.;
    std::future<void> worker_;

    void update(const unsigned char* p, std::size_t bytes) {
        const auto t = Clock::now();
        hash_.update(p, bytes);
        work_ += std::chrono::duration<double>(Clock::now() - t).count();
    }

    void consume() {
        std::size_t done = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [&] { return stop_ || published_ != done; });
            if (published_ == done) break;
            const auto end = published_;
            const auto offset = capacity_ ? done % capacity_ : done;
            const auto n = capacity_ ? std::min(end - done, capacity_ - offset) : end - done;
            const auto p = address_ + offset;
            lock.unlock();
            try {
                update(p, n);
            } catch (...) {
                lock.lock();
                failure_ = std::current_exception();
                ready_.notify_one();
                return;
            }
            done += n;
            if (capacity_) {
                lock.lock();
                consumed_ = done;
                ready_.notify_one();
            }
        }
    }

    void finish() {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            stop_ = true;
        }
        ready_.notify_one();
    }

public:
    explicit PrefixDigest(bool parallel, std::size_t capacity = 0) : capacity_(capacity) {
        if (parallel) {
            try {
                worker_ = std::async(std::launch::async, [this] { consume(); });
            } catch (const std::system_error&) {
                // Use the same sequential SHA-256 on the producer.
            }
        }
    }
    ~PrefixDigest() {
        if (worker_.valid()) {
            finish();
            worker_.wait();
        }
    }

    bool parallel() const { return worker_.valid(); }
    void reserve_through(std::size_t end) {
        if (!capacity_ || !parallel() || end <= capacity_) return;
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return consumed_ >= end - capacity_ || failure_; });
        if (failure_) std::rethrow_exception(failure_);
    }
    void publish(const void* data, std::size_t end) {
        const auto base = static_cast<const unsigned char*>(data);
        if (!parallel()) {
            update(base + (capacity_ ? published_ % capacity_ : published_), end - published_);
            published_ = end;
            return;
        }
        {
            std::lock_guard<std::mutex> guard(mutex_);
            address_ = base;
            published_ = end;
        }
        ready_.notify_one();
    }

    std::string digest(double& seconds) {
        if (parallel()) {
            finish();
            worker_.get();
            if (failure_) std::rethrow_exception(failure_);
        }
        seconds = work_;
        return hash_.final_hex();
    }
};

struct VerifiedReadTimes {
    bool parallel = false;
    int max_u8 = 0;
    double reserve = 0.;
    double read = 0.;
    double digest = 0.;
    double worker_time = 0.;
};

// The serialized form can be FP64 or losslessly encoded bytes. Compute
// the digest over the logical little-endian binary64 column in either
// case. A fractional value or negative zero restores the exact dense
// prefix. No cast to a byte is performed before full chunk certification.
// Only used on little-endian binary64 hosts.
template<class T>
void read_weight_stream(std::istream& stream, std::size_t count, bool byte_file,
                        const std::string& expected, const std::string& label,
                        VerifiedReadTimes& times, std::vector<T>& dense,
                        std::vector<std::uint8_t>& packed,
                        int (*certify)(const T*, std::size_t, const char*),
                        bool parallel = false) {
    using Clock = std::chrono::steady_clock;
    const auto t = Clock::now();
    const std::size_t chunk = std::min<std::size_t>(count, 1U << (parallel ? 16 : 15));
    std::vector<T> buffer(parallel ? std::min(count, 4 * chunk) : chunk);
    std::vector<std::uint8_t> raw(byte_file ? chunk : 0);
    packed.reserve(count);
    PrefixDigest digest(parallel, buffer.size() * sizeof(T));
    times.parallel = digest.parallel();
    std::exception_ptr invalid;
    bool compact = true;
    const auto start = Clock::now();
    times.reserve = std::chrono::duration<double>(start - t).count();
    for (std::size_t offset = 0; offset < count;) {
        const auto n = std::min(chunk, count - offset);
        digest.reserve_through((offset + n) * sizeof(T));
        auto* block = buffer.data() + offset % buffer.size();
        const auto bytes = static_cast<std::streamsize>(byte_file ? n : n * sizeof(T));
        auto* target = byte_file ? reinterpret_cast<char*>(raw.data())
                                 : reinterpret_cast<char*>(block);
        if (!stream.read(target, bytes) || stream.gcount() != bytes)
            throw std::runtime_error("short read from " + label);
        if (byte_file) std::copy_n(raw.data(), n, block);
        offset += n;
        digest.publish(buffer.data(), offset * sizeof(T));
        if (invalid) continue;  // Size and digest errors take precedence.
        if (byte_file) {
            const int high = *std::max_element(raw.data(), raw.data() + n);
            times.max_u8 = std::max(times.max_u8, high);
            packed.insert(packed.end(), raw.data(), raw.data() + n);
            continue;
        }
        int high;
        try {
            high = certify(block, n, "Weights must be finite nonnegative f64");
        } catch (const std::invalid_argument&) {
            invalid = std::current_exception();
            continue;
        }
        if (times.max_u8 >= 0)
            times.max_u8 = high < 0 ? -1 : std::max(times.max_u8, high);
        if (compact) {
            // Certification permits negative zero. Its sign is part of
            // snapshot identity, even though it has zero numerical cost.
            std::uint64_t bits = 0;
            for (std::size_t i = 0; i < n; ++i) {
                std::uint64_t value = 0;
                std::memcpy(&value, block + i, sizeof(T));
                bits |= value;
            }
            if (high < 0 || bits >> 63) {
                dense.reserve(count);
                dense.insert(dense.end(), packed.begin(), packed.end());
                std::vector<std::uint8_t>().swap(packed);
                compact = false;
            }
        }
        if (compact) packed.insert(packed.end(), block, block + n);
        else dense.insert(dense.end(), block, block + n);
    }
    const auto end = Clock::now();
    if (digest.digest(times.worker_time) != expected)
        throw std::runtime_error(label + " SHA-256 changed after validation");
    if (invalid) std::rethrow_exception(invalid);
    const double serial = times.parallel ? 0. : times.worker_time;
    times.read = std::chrono::duration<double>(end - start).count() - serial;
    times.digest = std::chrono::duration<double>(Clock::now() - end).count() + serial;
}

template<class T, class Storage = T>
std::vector<T> read_verified(std::istream& stream, std::size_t count, bool parallel,
                             const std::string& expected, const std::string& label,
                             VerifiedReadTimes& times,
                             bool verify = true, bool swap_expanded = false,
                             int (*certify)(const T*, std::size_t, const char*) = nullptr) {
    static_assert(std::is_arithmetic<T>::value, "Partition columns are numeric");
    using Clock = std::chrono::steady_clock;
    const auto t = Clock::now();
    std::vector<T> values;
    values.reserve(count);
    // Do not zero an entire column only to overwrite it with file data.
    std::vector<Storage> buffer(std::min(count, (std::size_t(1) << 20) / sizeof(T)));
    // Decode first. A numeric failure must never mask a short read or a
    // digest mismatch, and the vector remains private until both checks pass.
    std::exception_ptr invalid;
    PrefixDigest digest(parallel && verify);
    times.parallel = digest.parallel();
    const auto start = Clock::now();
    times.reserve = std::chrono::duration<double>(start - t).count();
    while (values.size() < count) {
        const auto n = std::min(buffer.size(), count - values.size());
        const auto bytes = static_cast<std::streamsize>(n * sizeof(Storage));
        if (!stream.read(reinterpret_cast<char*>(buffer.data()), bytes) ||
            stream.gcount() != bytes) {
            throw std::runtime_error("short read from " + label);
        }
        if (std::is_same<Storage, unsigned char>::value &&
            std::is_same<T, double>::value) {
            const auto peak = *std::max_element(buffer.data(), buffer.data() + n);
            times.max_u8 = std::max(times.max_u8, static_cast<int>(peak));
        }
        values.insert(values.end(), buffer.data(), buffer.data() + n);
        // The file may store exact byte costs. Hash the reconstructed
        // little-endian bytes, keeping identity independent of storage.
        if (swap_expanded) {
            auto* p = reinterpret_cast<unsigned char*>(values.data() + values.size() - n);
            for (std::size_t i = 0; i < n; ++i, p += sizeof(T))
                std::reverse(p, p + sizeof(T));
        }
        if (verify) digest.publish(values.data(), values.size() * sizeof(T));
        if (certify && !invalid) {
            try {
                const int high = certify(values.data() + (values.size() - n), n,
                                         "Weights must be finite nonnegative f64");
                // Ineligibility persists across chunks. Later values must
                // still be checked for negative or nonfinite costs.
                if (times.max_u8 >= 0)
                    times.max_u8 = high < 0 ? -1 : std::max(times.max_u8, high);
            } catch (const std::invalid_argument&) {
                invalid = std::current_exception();
            }
        }
    }
    const auto end = Clock::now();
    if (verify && digest.digest(times.worker_time) != expected) {
        throw std::runtime_error(label + " SHA-256 changed after validation");
    }
    if (invalid) std::rethrow_exception(invalid);
    // Report disjoint wall times. Worker time is diagnostic, not additive.
    const double serial = times.parallel ? 0. : times.worker_time;
    times.read = std::chrono::duration<double>(end - start).count() - serial;
    times.digest = std::chrono::duration<double>(Clock::now() - end).count() + serial;
    return values;
}

}  // namespace egmgpu
}  // namespace easygraph
