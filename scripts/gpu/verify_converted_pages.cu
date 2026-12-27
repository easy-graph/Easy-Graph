// Verify the single-partition handoff using a portable CPU SHA-256 per page.
#include "egmgpu_sha256.h"
#include "pagerank_cusparse_transpose.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace gpu_easygraph::runtime;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
void compare(const ConvertedPageDigests::Column& column, const std::vector<T>& host,
             bool enabled) {
    const auto bytes = host.size() * sizeof(T);
    const auto* src = reinterpret_cast<const unsigned char*>(host.data());
    if (!enabled) {
        require(column.hashes.empty() && !column.host && !column.size, "stale column");
        return;
    }
    require(column.host == host.data() && column.size == bytes, "column identity");
    require(column.hashes.size() == (bytes / 4096) * 32, "digest length");
    for (std::size_t i = 0; i < bytes / 4096; ++i) {
        easygraph::egmgpu::Sha256 hash;
        hash.update(src + i * 4096, 4096);
        const auto digest = hash.final_bytes();
        require(std::memcmp(digest.data(), column.hashes.data() + i * 32, 32) == 0,
                "converted page differs from host SHA-256");
    }
}

void run(int device, int caller, int rows, bool weighted, int mask,
         ConvertedPageDigests& hashes) {
    constexpr int degree = 32;
    const int arcs = rows * degree;
    std::vector<PageRankOutgoingPartition> inputs(1);
    auto& p = inputs.front();
    p.partition_id = 0;
    p.device_id = device;
    p.owned_vertex_count = rows;
    p.local_to_global.resize(rows);
    std::iota(p.local_to_global.begin(), p.local_to_global.end(), 0);
    p.owners.assign(rows, 0);
    p.outgoing_offsets.resize(rows + 1);
    p.outgoing_destinations.resize(arcs);
    if (weighted) p.outgoing_weights.resize(arcs);
    for (int i = 0; i < rows; ++i) {
        p.outgoing_offsets[i] = degree * i;
        for (int j = 0; j < degree; ++j) {
            const int k = degree * i + j;
            p.outgoing_destinations[k] = (143 * i + 37 * j + 91) % rows;
            if (weighted) p.outgoing_weights[k] = ((k * 17) % 239) * 0.125;
        }
    }
    p.outgoing_offsets[rows] = arcs;
    hashes.indices = (mask & 1) != 0;
    hashes.weights = (mask & 2) != 0;
    PageRankCuSparseTransposeMetrics metrics;
    const auto outgoing = page_rank_outgoing_views(inputs);
    const bool overlap = mask != 1;
    const auto call = [&](bool automatic, bool parallel, ConvertedPageDigests* columns) {
        return build_whole_contiguous_page_rank_cusparse_borrowed(
            outgoing, rows, false, device, &metrics, automatic, 1, columns, parallel);
    };
    const auto restored = [&]() {
        int id = -1;
        require(cudaGetDevice(&id) == cudaSuccess && id == caller,
                "the caller's current device changed");
    };
    int rejected = 0;
    if (weighted && rows == 131073 && mask == 3) {
        require(call(true, true, &hashes).empty() && metrics.declined &&
                std::string(metrics.declined) == "array_limit" &&
                !metrics.host_prepare_async && hashes.source.hashes.empty() &&
                hashes.weight.hashes.empty(), "workspace limit");
        restored();
        const auto invalid = [&](bool limit) {
            try {
                (void)call(limit, true, &hashes);
            } catch (const std::invalid_argument&) {
                restored();
                ++rejected;
                return;
            }
            throw std::runtime_error("invalid request accepted");
        };
        const auto weight = p.outgoing_weights.back();
        p.outgoing_weights.back() = -1.0;
        invalid(false);
        invalid(true);
        p.outgoing_weights.back() = std::numeric_limits<double>::quiet_NaN();
        invalid(false);
        p.outgoing_weights.back() = std::numeric_limits<double>::infinity();
        invalid(false);
        p.outgoing_weights.back() = weight;
        const auto vertex = p.outgoing_destinations.back();
        p.outgoing_destinations.back() = rows;
        invalid(false);
        p.outgoing_destinations.back() = vertex;
    }
    auto result = call(false, overlap, &hashes);
    require(metrics.conversion_performed && !metrics.declined && result.size() == 1,
            "transpose failed");
    restored();
    const auto& part = result.front();
    const bool eligible = arcs >= (1 << 22);
    const bool asynchronous = metrics.host_prepare_async;
    require(!asynchronous || (eligible && overlap), "unexpected host worker");
    require(metrics.host_csc_exposed_seconds >= 0 &&
            metrics.host_csc_exposed_seconds <= metrics.total_seconds,
            "invalid exposed allocation time");
    if (mask == 3 && eligible) {
        const auto other = call(false, false, nullptr);
        require(!metrics.host_prepare_async && other.size() == 1, "serial reference");
        const auto& serial = other.front();
        require(serial.incoming_offsets == part.incoming_offsets &&
                serial.incoming_sources == part.incoming_sources &&
                serial.incoming_weights == part.incoming_weights &&
                serial.owned_out_weight == part.owned_out_weight,
                "parallel host preparation changed the graph");
        restored();
    }
    compare(hashes.source, part.incoming_sources, eligible && hashes.indices);
    compare(hashes.weight, part.incoming_weights, eligible && hashes.weights && weighted);
    const auto& movement = hashes.metrics;
    require(!movement.h2d_bytes && !movement.peak_bytes, "unexpected device upload or allocation");
    require(movement.d2h_bytes == hashes.source.hashes.size() + hashes.weight.hashes.size()
            && movement.d2h_bytes * 128 == movement.reused_bytes, "extra transfer");
    std::cout << "{\"device\":" << device << ",\"caller\":" << caller
              << ",\"rows\":" << rows << ",\"weighted\":" << int(weighted)
              << ",\"mask\":" << mask << ",\"bytes\":" << movement.reused_bytes
              << ",\"output\":" << movement.d2h_bytes << ",\"chunks\":" << movement.chunks
              << ",\"async\":" << int(asynchronous) << ",\"rejected\":" << rejected
              << "}" << std::endl;
}
}

int main(int argc, char** argv) try {
    const int device = argc > 1 ? std::stoi(argv[1]) : 0;
    const int caller = argc > 2 ? std::stoi(argv[2]) : device;
    require(cudaSetDevice(caller) == cudaSuccess, "invalid caller");
    ConvertedPageDigests hashes;
    for (bool weighted : {true, false}) {
        for (int mask : {3, 0, 1, 2})
            run(device, caller, 131073, weighted, mask, hashes);
        run(device, caller, 131072, weighted, 3, hashes);
        run(device, caller, 131071, weighted, 3, hashes);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
