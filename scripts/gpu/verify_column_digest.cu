// Compare complete pages against the portable SHA-256 on the host.
// The normal library handles partial leaves on the host in both modes.
#include "egmgpu_sha256.h"
#include "pagerank_cusparse_transpose.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void verify(int device, std::size_t pages, std::size_t capacity, int offset) {
    constexpr std::size_t bytes = 4096, digest = 32;
    const auto limit = capacity * (bytes + digest);
    std::vector<unsigned char> input(pages * bytes + offset);
    std::vector<unsigned char> result(pages * digest + 2, 181);
    std::uint32_t x = 17;
    for (auto& byte : input) {
        x = x * 1664525U + 1013904223U;
        byte = static_cast<unsigned char>(x >> 24);
    }
    gpu_easygraph::runtime::PageRankDigestMetrics stats;
    int before = -1, after = -1;
    check(cudaGetDevice(&before) == cudaSuccess, "Cannot read current device");
    const auto* source = input.empty() ? nullptr : input.data() + offset;
    const bool accepted = gpu_easygraph::runtime::digest_page_rank_blocks(
        device, source, pages, result.data() + 1, limit, stats);
    check(cudaGetDevice(&after) == cudaSuccess && before == after, "Wrong caller device");
    check(result.front() == 181 && result.back() == 181, "Digest wrote past the target");
    check(accepted == (std::min(pages, capacity) >= 1024), "Unexpected resource refusal");
    if (!accepted) {
        check(std::all_of(result.begin(), result.end(), [](unsigned char b) { return b == 181; }),
              "Host fallback modified output");
        check(!stats.h2d_bytes && !stats.d2h_bytes && !stats.peak_bytes && !stats.chunks,
              "Transfer on refused call");
    } else {
        check(stats.peak_bytes <= limit && stats.h2d_bytes == bytes * pages &&
              stats.d2h_bytes == digest * pages && stats.chunks != 0, "Wrong device traffic");
        for (std::size_t page = 0; page < pages; ++page) {
            easygraph::egmgpu::Sha256 hash;
            hash.update(source + page * bytes, bytes);
            const auto h = hash.final_bytes();
            check(std::memcmp(result.data() + 1 + page * digest, h.data(), digest) == 0,
                  "Leaf differs from CPU SHA-256");
        }
    }
    std::cout << "{\"device\":" << device << ",\"pages\":" << pages
              << ",\"capacity\":" << capacity << ",\"offset\":" << offset
              << ",\"h2d\":" << stats.h2d_bytes << ",\"d2h\":" << stats.d2h_bytes
              << ",\"peak\":" << stats.peak_bytes << ",\"chunks\":" << stats.chunks
              << "}" << std::endl;
}
}

int main(int argc, char** argv) try {
    const int device = argc > 1 ? std::stoi(argv[1]) : 0;
    check(device >= 0, "Expected a visible device");
    if (argc > 2)
        check(cudaSetDevice(std::stoi(argv[2])) == cudaSuccess, "Invalid caller device");
    else
        check(cudaSetDevice(device) == cudaSuccess, "Cannot select device");
    for (int offset : {0, 13}) {
        for (unsigned size : {0U, 1U, 1023U, 1024U, 1025U, 1087U, 1088U, 4097U})
            verify(device, size, 1024, offset);
        for (unsigned limit : {0U, 1023U, 2047U, 65536U})
            verify(device, 4099, limit, offset);
    }
    verify(device, 32769, 65536, 3);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
