#pragma once

#include <runtime/compact_workflow.h>
#include <runtime/compact_output.h>
#include "egmgpu_cupy_transfer.h"
#include <cuda_runtime_api.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <mutex>
#include <atomic>
#include <future>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>
#include <memory>
#include <utility>

namespace easygraph_compact {
namespace py = pybind11;

template <class T>
std::vector<T> own(const py::array& data, py::ssize_t maximum) {
    if (!py::array_t<T>::check_(data) || data.ndim() != 1 || data.size() > maximum ||
        !(data.flags() & py::array::c_style))
        throw py::value_error("Expected a contiguous compact CSR column");
    std::vector<T> result(data.size());
    if (!result.empty()) std::memcpy(result.data(), data.data(), data.nbytes());
    return result;
}

using Topology = gpu_easygraph::compact::Topology;

inline std::unique_ptr<Topology> prepare(const py::array& row, const py::array& col,
                                         bool incoming) {
    auto r = own<int>(row, (1 << 18) + 1);
    auto c = own<int>(col, 1 << 21);
    py::gil_scoped_release release;
    return std::unique_ptr<Topology>(new Topology(std::move(r), std::move(c), incoming));
}

using Snapshot = gpu_easygraph::compact::Layout;

// The objects passed to pybind11 keep the columns alive until both
// uploads finish. A snapshot retains only validated device data.
struct Columns {
    int n, m;
    const int *offsets, *targets;
    const std::uint8_t* costs;
    bool incoming, directed;

    std::unique_ptr<Snapshot> upload(int device, int remote = -1) const {
        return std::unique_ptr<Snapshot>(
            new Snapshot(device, n, m, offsets, targets, costs, incoming, directed, remote));
    }
};

inline Columns columns(const py::array& row, const py::array& col, const py::object& weight,
                       bool incoming, bool directed) {
    auto compact = [](const py::array& a) {
        return py::array_t<int>::check_(a) && a.ndim() == 1 && (a.flags() & py::array::c_style);
    };
    if (!compact(row) || !compact(col) || row.size() < 2 || row.size() - 1 > (1 << 27) ||
        !col.size() || col.size() > INT_MAX - 256)
        throw py::value_error("Expected nonempty contiguous int32 CSR arrays");
    const auto* offsets = static_cast<const int*>(row.data());
    const auto* targets = static_cast<const int*>(col.data());
    const std::uint8_t* data = nullptr;
    py::array column;
    if (!weight.is_none()) {
        if (!py::isinstance<py::array>(weight)) throw py::value_error("Expected byte costs");
        column = weight.cast<py::array>();
        if (!py::array_t<std::uint8_t>::check_(column) || column.ndim() != 1 ||
            column.size() != col.size() || !(column.flags() & py::array::c_style))
            throw py::value_error("Expected one contiguous byte per arc");
        data = static_cast<const std::uint8_t*>(column.data());
    }
    const int n = int(row.size() - 1), m = int(col.size());
    return {n, m, offsets, targets, data, incoming, directed};
}

inline py::array host_vector(int n, bool integers, bool zero) {
    if (zero && n >= (1 << 16)) {
        // calloc may provide untouched zero pages. The NumPy base owns
        // this private mapping even if the reader has already gone away.
        std::unique_ptr<int, decltype(&std::free)> data(
            static_cast<int*>(std::calloc(n, sizeof(int))), &std::free);
        if (!data) throw std::bad_alloc();
        py::capsule owner(data.get(), [](void* ptr) { std::free(ptr); });
        int* output = data.release();
        return py::array_t<int>({n}, {sizeof(int)}, output, owner);
    }
    return py::array(integers ? py::dtype::of<int>() : py::dtype::of<double>(),
                     py::array::ShapeContainer{n});
}

// Two layouts must be constructed together. The paired interface cannot
// mix unrelated same-sized graphs, or patch just one of the replicas.
inline py::array path_vector(int n, bool integers) {
    using Storage = gpu_easygraph::compact::PathStorage;
    const auto bytes = static_cast<std::size_t>(n) * (integers ? sizeof(int) : sizeof(double));
    if (Storage::supported(bytes)) {
        std::unique_ptr<Storage> storage(new Storage());
        if (void* start = storage->allocate(bytes)) {
            py::capsule owner(storage.get(), [](void* p) { delete static_cast<Storage*>(p); });
            storage.release();
            if (integers) return py::array_t<int>({n}, {sizeof(int)}, static_cast<int*>(start), owner);
            return py::array_t<double>({n}, {sizeof(double)}, static_cast<double*>(start), owner);
        }
    }
    return host_vector(n, integers, false);
}

// A returned array owns the storage until its last view disappears.
// Only fully overwritten BFS, SSSP and PageRank vectors use this slot.
// Registrations end with the layout, including for outputs still held by Python.
class OutputSpace {
    using Storage = gpu_easygraph::compact::PathStorage;
    static constexpr std::size_t budget = std::size_t{384} << 20;
    static std::atomic<std::size_t>& used() {
        static std::atomic<std::size_t> idle{0};
        return idle;
    }

    static std::atomic<std::size_t>& registered_bytes() {
        static std::atomic<std::size_t> bytes{0};
        return bytes;
    }
    struct Slot {
        Storage mapping;
        std::size_t bytes;
        void* address;
        bool tried = false;
#if defined(__linux__)
        pid_t owner = 0;
#endif
        int device = -1;
        explicit Slot(std::size_t size) : bytes(size), address(mapping.allocate(size)) {}

        // Only a returned, private mapping is eligible. Never register a
        // user's array, the first output, or more than one slot per reader.
        bool promote(int target, int peer) {
            constexpr auto limit = std::size_t{192} << 20;
            if (tried || bytes > limit || !address || target < 0)
                return false;
            int current = -1;
            if (cudaGetDevice(&current) != cudaSuccess || (current != target && current != peer) ||
                cudaPeekAtLastError() != cudaSuccess)
                return false;
            auto reserved = registered_bytes().load(std::memory_order_relaxed);
            do {
                if (reserved > limit - bytes) return false;
            } while (!registered_bytes().compare_exchange_weak(
                reserved, reserved + bytes, std::memory_order_relaxed));
            tried = true;
            const auto status = cudaHostRegister(
                address, bytes, peer < 0 ? cudaHostRegisterDefault : cudaHostRegisterPortable);
            if (status == cudaSuccess) {
                device = current;
#if defined(__linux__)
                owner = ::getpid();
#endif
                return true;
            }
            registered_bytes().fetch_sub(bytes, std::memory_order_relaxed);
            // Some drivers and constrained hosts reject page locking. A
            // normal synchronous download still owns the exact same array.
            if (status != cudaErrorMemoryAllocation && status != cudaErrorNotSupported &&
                status != cudaErrorHostMemoryAlreadyRegistered && status != cudaErrorNotPermitted)
                throw std::runtime_error(cudaGetErrorString(status));
            cudaGetLastError();
            return false;
        }

        void unpin() noexcept {
            if (device < 0) return;
#if defined(__linux__)
            // A child never owns a parent's CUDA registration.
            if (::getpid() != owner) return;
#endif
            int old = -1;
            if (cudaGetDevice(&old) == cudaSuccess &&
                (old == device || cudaSetDevice(device) == cudaSuccess)) {
                cudaHostUnregister(address);
                if (old != device) cudaSetDevice(old);
            }
            registered_bytes().fetch_sub(bytes, std::memory_order_relaxed);
            device = -1;
        }

        ~Slot() { unpin(); }
    };

    struct Idle {
        std::mutex lock;
        const bool pageable;
        std::vector<std::shared_ptr<Slot>> spare;

        explicit Idle(bool shared) : pageable(shared) {
            // Return runs in a capsule destructor and must not allocate.
            spare.reserve(pageable ? budget / (16u << 20) : 1);
        }

        ~Idle() { release_unused(); }

        std::shared_ptr<Slot> take(std::size_t size) {
            std::lock_guard<std::mutex> guard(lock);
            auto it = spare.begin();
            if (pageable) {
                while (it != spare.end() && (*it)->bytes != size) ++it;
            }
            if (it == spare.end()) return {};
            auto slot = std::move(*it);
            spare.erase(it);
            used().fetch_sub(slot->bytes, std::memory_order_relaxed);
            return slot;
        }

        bool release_unused() {
            std::lock_guard<std::mutex> guard(lock);
            if (spare.empty()) return false;
            for (const auto& item : spare)
                used().fetch_sub(item->bytes, std::memory_order_relaxed);
            spare.clear();
            return true;
        }

        void offer(std::shared_ptr<Slot>& slot) {
            std::lock_guard<std::mutex> guard(lock);
            if (!pageable && !spare.empty()) return;
            if (pageable) {
                // Include the alignment padding. Leave room for native readers.
                auto mapped = slot->mapping.mapped_bytes();
                for (const auto& item : spare) mapped += item->mapping.mapped_bytes();
                if (mapped > (std::size_t{256} << 20)) return;
            }
            const auto size = slot->bytes;
            auto reserved = used().load(std::memory_order_relaxed);
            do {
                if (reserved > budget - size) return;
            } while (!used().compare_exchange_weak(
                reserved, reserved + size, std::memory_order_relaxed));
            if (pageable) {
                // A released result is disposable under host memory pressure.
                // Never mark a registered reader's slot reclaimable.
#if defined(__linux__) && defined(MADV_FREE)
                if (::madvise(slot->address, size, MADV_FREE) == 0) {
                    spare.push_back(std::move(slot));
                    return;
                }
#endif
                used().fetch_sub(size, std::memory_order_relaxed);
                return;
            }
            spare.push_back(std::move(slot));
        }
    };

    struct Borrowed {
        std::weak_ptr<Idle> owner;
        std::shared_ptr<Slot> slot;
        ~Borrowed() {
            if (slot && slot->address) {
                if (auto back = owner.lock()) back->offer(slot);
            }
        }
    };

    std::shared_ptr<Idle> idle;
    std::weak_ptr<Slot> registered;

public:
    // A path pair can download into independent slots from either context.
    int device = -1, peer = -1;

    explicit OutputSpace(bool pageable = false) : idle(std::make_shared<Idle>(pageable)) {}

    ~OutputSpace() {
        if (auto slot = registered.lock()) slot->unpin();
    }

    py::array vector(int n, bool integers, bool path) {
        const auto size = std::size_t(n) * (integers ? sizeof(int) : sizeof(double));
        if (size > budget || !Storage::supported(size, peer >= 0))
            return path ? path_vector(n, integers) : host_vector(n, integers, false);
        std::unique_ptr<Borrowed> ticket(new Borrowed());
        ticket->owner = idle;
        ticket->slot = idle->take(size);
        if (!ticket->slot || ticket->slot->bytes != size) {
            ticket->slot.reset();
            ticket->slot = std::make_shared<Slot>(size);
            if (!ticket->slot->address && idle->release_unused())
                ticket->slot = std::make_shared<Slot>(size);
        } else if (!idle->pageable && registered.expired() && ticket->slot->promote(device, peer)) {
            registered = ticket->slot;
        }
        auto* ptr = ticket->slot->address;
        if (!ptr) return host_vector(n, integers, false);
        py::capsule owner(ticket.get(), [](void* p) { delete static_cast<Borrowed*>(p); });
        ticket.release();
        if (integers) return py::array_t<int>({n}, {sizeof(int)}, static_cast<int*>(ptr), owner);
        return py::array_t<double>({n}, {sizeof(double)}, static_cast<double*>(ptr), owner);
    }

    static std::size_t bytes() { return used().load(std::memory_order_relaxed); }
    static std::size_t pinned() { return registered_bytes().load(std::memory_order_relaxed); }
};
template <class Apply>
void with_costs(const Snapshot* view, std::mutex& lock, const py::object& positions,
                const py::array& weight, Apply apply) {
    const bool full = positions.is_none();
    std::vector<int> order;
    std::vector<std::uint8_t> values;
    const std::uint8_t* costs = nullptr;
    if (full) {
        if (!py::array_t<std::uint8_t>::check_(weight) || weight.ndim() != 1 ||
            weight.size() != view->entries() || !(weight.flags() & py::array::c_style))
            throw py::value_error("Expected a complete byte column");
        costs = static_cast<const std::uint8_t*>(weight.data());
    } else {
        if (!py::isinstance<py::array>(positions))
            throw py::value_error("Expected an int32 array of arc positions");
        order = own<int>(positions.cast<py::array>(), view->size());
        values = own<std::uint8_t>(weight, view->size());
        if (order.empty() || order.size() != values.size())
            throw py::value_error("Expected one byte per modified arc");
        costs = values.data();
    }
    const int count = int(weight.size());
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> guard(lock);
    apply(count, full ? nullptr : order.data(), costs);
}

class PairedReader {
    OutputSpace outputs, scratch;
    std::unique_ptr<Snapshot> view, other;
    std::mutex lock;
    bool consistent = true;

    void require_consistent() const {
        if (!consistent)
            throw std::runtime_error("Discard this pair after a failed weight update");
    }

public:
    PairedReader(int first, int second, const py::array& row, const py::array& col,
                 const py::object& weight, bool incoming, bool directed, bool exchange) {
        if (first < 0 || second < 0 || first == second)
            throw py::value_error("Expected distinct CUDA devices");
        outputs.device = scratch.device = first;
        outputs.peer = scratch.peer = second;
        const Columns args = columns(row, col, weight, incoming, directed);
        py::gil_scoped_release release;
        std::future<std::unique_ptr<Snapshot>> task;
        try {
            task = std::async(std::launch::async, [=] {
                // Bind this temporary thread to its assigned device before
                // the layout guard inspects the current ordinal.
                if (cudaSetDevice(second) != cudaSuccess)
                    throw std::runtime_error("Unable to select the second CUDA device");
                return args.upload(second, exchange ? first : -1);
            });
        } catch (const std::system_error&) {
            // The caller can still complete both uploads serially.
        }
        view = args.upload(first, exchange ? second : -1);
        other = task.valid() ? task.get() : args.upload(second, exchange ? first : -1);
    }

    py::tuple memory() const {
        return py::make_tuple(py::none(), view->bytes() + other->bytes());
    }

    py::tuple update_shape() const { return py::make_tuple(view->size(), view->entries()); }

    void update(const py::object& positions, const py::array& weight) {
        with_costs(view.get(), lock, positions, weight,
                   [this](int count, const int* order, const std::uint8_t* costs) {
            // No reader can observe a half-applied change. If either
            // upload fails the cache drops both layouts together.
            require_consistent();
            consistent = false;
            view->update(count, order, costs);
            other->update(count, order, costs);
            consistent = true;
        });
    }

    py::tuple allocations() const {
        return py::make_tuple(py::make_tuple(view->address(), view->bytes()),
                              py::make_tuple(other->address(), other->bytes()));
    }

    bool linked() const { return view->linked(*other); }

    py::tuple query(const std::string& op, int source, bool weighted, double alpha,
                   double threshold, int limit, bool traffic = false, bool feedback = false,
                   bool transport = false) {
        using Op = gpu_easygraph::compact::Layout::Op;
        Op code;
        if (op == "bfs") code = Op::Bfs;
        else if (op == "sssp") code = Op::Paths;
        else if (op == "wcc") code = Op::Components;
        else if (op == "pr") code = Op::PageRank;
        else throw py::value_error("Unsupported paired CSR request");
        const bool integers = code == Op::Bfs || code == Op::Components;
        const bool cleared = op == "wcc" && view->size() >= (1 << 16);
        const bool path = code == Op::Paths || code == Op::Bfs;
        py::array result = code == Op::Components
                               ? host_vector(view->size(), true, cleared)
                               : outputs.vector(view->size(), integers, true);
        py::array alternate;
        const bool need_slot = path && view->size() < gpu_easygraph::compact::packed_path_min_rows &&
                               !(transport && linked());
        if (need_slot) alternate = scratch.vector(view->size(), integers, true);
        auto* other_out = need_slot ? alternate.mutable_data() : nullptr;
        auto* out = result.mutable_data();
        int steps = 0;
        std::uint64_t staged = 0, peer_bytes = 0;
        gpu_easygraph::compact::RankTraffic report;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            require_consistent();
            steps = view->paired(*other, code, source, weighted, alpha, threshold, limit,
                                 out, other_out, &staged, cleared, feedback ? &report : nullptr,
                                 transport ? &peer_bytes : nullptr);
        }
        if (transport) return py::make_tuple(
            result, steps, staged, peer_bytes, report.delta_steps, report.sent, report.saved);
        if (feedback) return py::make_tuple(
            result, steps, staged, report.delta_steps, report.sent, report.saved);
        if (traffic) return py::make_tuple(result, steps, staged);
        return py::make_tuple(result, steps);
    }
};

class Reader {
    OutputSpace outputs;
    std::unique_ptr<gpu_easygraph::compact::Layout> view;
    std::mutex lock;

public:
    Reader(int device, const py::array& row, const py::array& col, const py::object& weight,
           bool incoming) {
        upload(device, *prepare(row, col, incoming), weight);
    }

    Reader(int device, const py::array& row, const py::array& col, const py::object& weight,
           bool incoming, bool directed) {
        const Columns args = columns(row, col, weight, incoming, directed);
        py::gil_scoped_release release;
        view = args.upload(device);
        outputs.device = device;
    }

    Reader(int device, const Topology& topology, const py::object& weight) {
        upload(device, topology, weight);
    }

    void upload(int device, const Topology& topology, const py::object& weight) {
        if (device < 0) throw py::value_error("Invalid compact request");
        std::vector<std::uint8_t> w;
        if (!weight.is_none()) {
            if (!py::isinstance<py::array>(weight))
                throw py::value_error("Expected a byte weight column");
            w = own<std::uint8_t>(weight.cast<py::array>(), topology.entries());
            if (w.size() != topology.entries()) throw py::value_error("Missing compact weights");
        }
        py::gil_scoped_release release;
        view.reset(
            new gpu_easygraph::compact::Layout(device, topology, w.empty() ? nullptr : w.data()));
    }

    py::tuple update_shape() const { return py::make_tuple(view->size(), view->entries()); }

    void update(const py::object& positions, const py::array& weight) {
        with_costs(view.get(), lock, positions, weight,
                   [this](int count, const int* order, const std::uint8_t* costs) {
            view->update(count, order, costs);
        });
    }

    py::tuple memory() const { return py::make_tuple(view->address(), view->bytes()); }

    py::tuple rank(double alpha, double threshold, int limit, bool mixed) {
        py::array result = outputs.vector(view->size(), false, false);
        auto* out = static_cast<double*>(result.mutable_data());
        int steps = 0, warm = 0;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            steps = view->pagerank(alpha, threshold, limit, out, mixed ? &warm : nullptr);
        }
        return py::make_tuple(result, steps, warm);
    }

    py::object strong() {
        py::array_t<int> result(view->size());
        auto* out = result.mutable_data();
        bool ok;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            ok = view->strong(out);
        }
        if (!ok) return py::none();
        return result;
    }

    py::object ego(int slots, int rows) {
        if (rows < 1 || rows > 4) throw py::value_error("Invalid ego output shape");
        py::array_t<double> result({rows, view->size()});
        auto* out = result.mutable_data();
        bool ok;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            ok = view->ego(slots, rows, out);
        }
        if (!ok) return py::none();
        return result;
    }

    py::object forest(const py::array& edges, bool ordered) {
        // Copy before releasing the GIL. Range-check the actual copy that
        // will reach the device, including unaligned or shared arrays.
        if (edges.ndim() != 2 || edges.shape(1) != 2 || edges.shape(0) > (1 << 21) ||
            !(edges.flags() & py::array::c_style) || !edges.dtype().is(py::dtype::of<int>()))
            throw py::value_error("Expected a bounded contiguous int32 array of vertex pairs");
        const int count = static_cast<int>(edges.shape(0));
        std::vector<int> ranked(count * 2);
        if (count) std::memcpy(ranked.data(), edges.data(), ranked.size() * sizeof(int));
        py::array_t<int> result({ordered ? 2 : 1, view->size()});
        auto* out = result.mutable_data();
        bool ok;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            ok = view->forest(ranked.data(), count, ordered, out);
        }
        if (!ok) return py::none();
        return result;
    }

    py::array clustering() {
        py::array_t<double> result(view->size());
        auto* out = result.mutable_data();
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            view->clustering(out);
        }
        return result;
    }

    py::object centrality(bool bc, bool endpoints, bool directed, int depth_limit, int width,
                          bool paired, const py::object& sources) {
        if (paired && !bc) throw py::value_error("Only Brandes can produce two vectors");
        std::vector<int> selected;
        if (!sources.is_none()) {
            if (bc || !py::isinstance<py::array>(sources))
                throw py::value_error("Expected int32 closeness sources");
            selected = own<int>(sources.cast<py::array>(), view->size());
            if (selected.empty()) throw py::value_error("Expected nonempty closeness sources");
        }
        const int count = sources.is_none() ? view->size() : static_cast<int>(selected.size());
        py::array_t<double> result(count), tail(paired ? view->size() : 0);
        auto* out = result.mutable_data();
        auto* other = paired ? tail.mutable_data() : nullptr;
        int hops;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            hops = view->centrality(bc, endpoints, directed, depth_limit, width, out, other,
                                    selected.empty() ? nullptr : selected.data(), count);
        }
        if (hops < 0) return py::none();
        return py::make_tuple(result, tail, hops);
    }

    py::array core(bool directed) {
        py::array result(py::dtype::of<int>(), py::array::ShapeContainer{view->size()});
        auto* out = static_cast<int*>(result.mutable_data());
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            view->core_numbers(directed, out);
        }
        return result;
    }

    py::tuple query(const std::string& op, int source, bool weighted, double alpha,
                    double threshold, int limit) {
        const bool integers = op == "bfs" || op == "wcc";
        if (!integers && op != "sssp" && op != "pr")
            throw py::value_error("Unknown compact CUDA operation");
        const bool cleared = op == "wcc" && view->size() >= (1 << 16);
        py::array result = op == "bfs" || op == "sssp"
                               ? outputs.vector(view->size(), integers, true)
                               : host_vector(view->size(), integers, cleared);
        auto* out = result.mutable_data();
        int steps = 0;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(lock);
            if (op == "bfs") view->bfs(source, static_cast<int*>(out));
            if (op == "wcc") view->components(static_cast<int*>(out), cleared);
            if (op == "sssp") view->paths(source, weighted, static_cast<double*>(out));
            if (op == "pr")
                steps = view->pagerank(alpha, threshold, limit, static_cast<double*>(out));
        }
        return py::make_tuple(result, steps);
    }
};

// For a fixed single GPU, selection and peer scoring have already finished.
// Keep this probe on the calling thread's current CUDA ordinal. It must not
// switch contexts (and thus start a context on some other visible card).
inline std::size_t active_free(int device) {
    int current = -1;
    int major = 0;
    std::size_t free = 0, total = 0;
    if (device < 0 || cudaGetDevice(&current) != cudaSuccess || current != device
        || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess
        || major < 6 || cudaMemGetInfo(&free, &total) != cudaSuccess)
        return 0;
    return free;
}

// Explicit device pairs have no placement step. Probe each selected
// ordinal and restore the caller's device even on an incompatible build.
// Without a selected current ordinal leave discovery to the regular API.
inline std::size_t paired_free(int a, int b, bool parallel) {
    int current = -1, count = 0;
    if (a < 0 || b < 0 || a == b || cudaGetDeviceCount(&count) != cudaSuccess ||
        a >= count || b >= count || cudaGetDevice(&current) != cudaSuccess ||
        (current != a && current != b)) return 0;
    struct Reset {
        int device;
        ~Reset() { cudaSetDevice(device); }
    } restore{current};
    const int remote = current == a ? b : a;
    auto probe = [remote]() -> std::size_t {
        if (cudaSetDevice(remote) != cudaSuccess ||
            !gpu_easygraph::compact::available(remote)) return 0;
        return active_free(remote);
    };
    std::future<std::size_t> pending;
    try {
        // Only a cold pair can amortize the cost of starting a helper thread.
        if (parallel) pending = std::async(std::launch::async, probe);
    } catch (const std::system_error&) {
        // Thread creation is optional; preserve the serial path.
    }
    if (!gpu_easygraph::compact::available(current)) return 0;
    const auto local = active_free(current);
    return std::min(local, pending.valid() ? pending.get() : probe());
}

// A large cooperative result may outlive the pinned transfer budget.
// The writable pages belong to this result, including through NumPy slices.
// Never register them with CUDA or hold them in the graph cache.
inline py::object pageable_result(std::size_t bytes, OutputSpace* space) {
    using Storage = gpu_easygraph::compact::PathStorage;
    if (!Storage::supported(bytes) || bytes % sizeof(int)) return py::none();
    const int n = static_cast<int>(bytes / sizeof(int));
    auto output = space ? space->vector(n, true, true) : path_vector(n, true);
    void* start = output.mutable_data();
    {
        py::gil_scoped_release release;
        Storage::prepare(start, bytes);
    }
    return output;
}

inline void bind(py::module_& m) {
    m.def(
        "_compact_connected",
        [](int device, const py::array& pairs) {
            if (!py::array_t<int>::check_(pairs) || pairs.ndim() != 1 ||
                !(pairs.flags() & py::array::c_style) || !pairs.size() ||
                pairs.size() > (1 << 28) || pairs.size() % 2)
                throw py::value_error("Expected a flat pair of int32 neighbors per row");
            const int count = static_cast<int>(pairs.size() / 2);
            const auto* data = static_cast<const int*>(pairs.data());
            py::gil_scoped_release release;
            return Snapshot::connected_sample(device, count, data);
        },
        py::arg("device"), py::arg("pairs").noconvert());
    m.def("_recyclable_output_bytes", &OutputSpace::bytes);
    m.def("_registered_output_bytes", &OutputSpace::pinned);
    m.def("_graph_upload", &easygraph_cupy::upload, py::arg("column").noconvert());
    py::class_<OutputSpace>(m, "_PageableOutputs")
        .def(py::init([] { return new OutputSpace(true); }));
    m.def("_pageable_result", &pageable_result, py::arg("bytes"), py::arg("space") = nullptr);
    m.def("_compact_pair_bytes", &paired_free, py::arg("first"), py::arg("second"),
          py::arg("parallel") = true,
          py::call_guard<py::gil_scoped_release>());
    m.def("_compact_free_bytes", &active_free, py::arg("device"),
          py::call_guard<py::gil_scoped_release>());
    m.def("_compact_cooperative", &gpu_easygraph::compact::available, py::arg("device"),
          py::call_guard<py::gil_scoped_release>());
    py::class_<Topology>(m, "_CompactTopology")
        .def(py::init(&prepare), py::arg("row").noconvert(), py::arg("col").noconvert(),
             py::arg("incoming"))
        .def_property_readonly("incoming", &Topology::incoming)
        .def_property_readonly("nbytes", &Topology::bytes);
    py::class_<PairedReader>(m, "_CompactPair")
        .def(py::init<int, int, const py::array&, const py::array&, const py::object&, bool, bool, bool>(),
             py::arg("first"), py::arg("second"), py::arg("row").noconvert(),
             py::arg("col").noconvert(), py::arg("weight"), py::arg("incoming"), py::arg("directed"),
             py::arg("exchange") = false)
        .def_property_readonly("_linked", &PairedReader::linked)
        .def("query", &PairedReader::query, py::arg("op"), py::arg("source") = 0,
             py::arg("weighted") = false, py::arg("alpha") = 0.85, py::arg("threshold") = 1e-6,
             py::arg("limit") = 200, py::arg("traffic") = false,
             py::arg("feedback") = false, py::arg("transport") = false)
        .def("_component_exchange", [](PairedReader& pair) {
            return pair.query("wcc", 0, false, 0., 0., 0, true);
        })
        .def("_rank_feedback", [](PairedReader& pair, double alpha, double threshold, int limit) {
                 return pair.query("pr", 0, false, alpha, threshold, limit, true, true);
             }, py::arg("alpha"), py::arg("threshold"), py::arg("limit"))
        .def("_rank_exchange", [](PairedReader& pair, double alpha, double threshold, int limit) {
                 return pair.query("pr", 0, false, alpha, threshold, limit, true);
             }, py::arg("alpha"), py::arg("threshold"), py::arg("limit"))
        .def("_update_costs", &PairedReader::update, py::arg("positions"), py::arg("weight").noconvert())
        .def_property_readonly("_update_shape", &PairedReader::update_shape)
        .def_property_readonly("_device_allocations", &PairedReader::allocations)
        .def_property_readonly("_device_allocation", &PairedReader::memory);
    py::class_<Reader>(m, "_CompactWorkflow")
        .def(py::init<int, const Topology&, const py::object&>(), py::arg("device"),
             py::arg("topology"), py::arg("weight"))
        .def(py::init<int, const py::array&, const py::array&, const py::object&, bool>(),
             py::arg("device"), py::arg("row").noconvert(), py::arg("col").noconvert(),
             py::arg("weight"), py::arg("incoming"))
        .def("_core", &Reader::core, py::arg("directed"))
        .def("_clustering", &Reader::clustering)
        .def("_strong", &Reader::strong)
        .def("_ego", &Reader::ego, py::arg("slots"), py::arg("rows"))
        .def("_forest", &Reader::forest, py::arg("edges").noconvert(), py::arg("ordered"))
        .def("_centrality", &Reader::centrality, py::arg("bc"), py::arg("endpoints"),
             py::arg("directed"), py::arg("depth_limit"), py::arg("width"), py::arg("paired"),
             py::arg("sources") = py::none())
        .def("query", &Reader::query, py::arg("op"), py::arg("source") = 0,
             py::arg("weighted") = false, py::arg("alpha") = 0.85, py::arg("threshold") = 1e-6,
             py::arg("limit") = 200)
        .def("_rank_steps", &Reader::rank, py::arg("alpha"), py::arg("threshold"), py::arg("limit"),
             py::arg("mixed"))
        .def("_update_costs", &Reader::update, py::arg("positions"), py::arg("weight").noconvert())
        .def_property_readonly("_update_shape", &Reader::update_shape)
        .def_property_readonly("_device_allocation", &Reader::memory);
    m.attr("_compact_shared_path_scratch") = true;
    m.def(
        "_compact_snapshot",
        [](int device, const py::array& row, const py::array& col, const py::object& cost,
           bool incoming, bool directed) {
            return std::unique_ptr<Reader>(new Reader(device, row, col, cost, incoming, directed));
        },
        py::arg("device"), py::arg("row").noconvert(), py::arg("col").noconvert(),
        py::arg("weight"), py::arg("incoming"), py::arg("directed"));
}
}  // namespace easygraph_compact
