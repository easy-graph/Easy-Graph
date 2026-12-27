// Compile with dynamic_weight_scatter.cu. Every output word, including
// sentinels, must be bit-identical to an independently restored FP64 base.
#include "egmgpu_wire_encoding.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t eggpu_dynamic_expand_f64(
    double*, const unsigned char*, std::size_t, int);
extern "C" cudaError_t eggpu_dynamic_scatter_f64(
    double*, const int*, const double*, std::size_t);

namespace {
using namespace eg_transfer;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void require(bool value) {
    if (!value) throw std::runtime_error("weight restoration mismatch");
}

template<class T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(std::size_t n) { check(cudaMalloc(&p, n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

void one(int device, int start, std::size_t n, std::size_t tile) {
    const bool pairs_mode = start >= 0;
    const std::size_t per = pairs_mode ? 2u : 1u;
    std::vector<double> ref(n+2);
    ref.front() = -91.25;
    ref.back() = 91.25;
    for (std::size_t i=0; i<n; ++i)
        ref[i+1] = pairs_mode ? start + (i*13)%16 : (i*251+37)%256;
    std::vector<Byte> wire((n+per-1)/per);
    if (pairs_mode)
        require(pairs(ref.data()+1, n, wire.data(), start, scalar)==Packing::Success);
    else require(scalar(ref.data()+1, n, wire.data()));
    Buffer<double> output(n+2);
    Buffer<Byte> scratch(std::min(tile, wire.size()));
    check(cudaMemset(output.p, 0x7f, (n+2)*sizeof(double)));
    check(cudaMemcpy(output.p, ref.data(), sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(output.p+n+1, &ref.back(), sizeof(double), cudaMemcpyHostToDevice));
    int batches=0;
    for (std::size_t i=0; i<wire.size(); i+=tile) {
        const auto bytes = std::min(tile, wire.size()-i);
        const auto offset = per*i;
        check(cudaMemcpy(scratch.p, wire.data()+i, bytes, cudaMemcpyHostToDevice));
        check(eggpu_dynamic_expand_f64(output.p+1+offset, scratch.p,
                                       std::min(bytes*per, n-offset), start));
        ++batches;
    }
    std::vector<double> read(n+2);
    auto verify = [&]() {
        check(cudaMemcpy(read.data(), output.p, read.size()*sizeof(double), cudaMemcpyDeviceToHost));
        require(!std::memcmp(ref.data(), read.data(), read.size()*sizeof(double)));
    };
    verify();
    const int positions[] = {0, int(n/2), int(n-1)};
    const double overlay[] = {3.125, -0.0, 319.875};
    Buffer<int> ix(3);
    Buffer<double> values(3);
    check(cudaMemcpy(ix.p, positions, sizeof(positions), cudaMemcpyHostToDevice));
    check(cudaMemcpy(values.p, overlay, sizeof(overlay), cudaMemcpyHostToDevice));
    check(eggpu_dynamic_scatter_f64(output.p+1, ix.p, values.p, 3));
    for (int k=0; k<3; ++k) ref[1+positions[k]]=overlay[k];
    verify();
    std::cout << "{\"device\":" << device << ",\"origin\":" << start << ",\"values\":" << n
              << ",\"wire_bytes\":" << wire.size() << ",\"tile\":" << tile
              << ",\"batches\":" << batches << ",\"words_compared\":" << 2*(n+2) << "}\n";
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc!=2) throw std::invalid_argument("Pass the CUDA device index");
    const int device=std::stoi(argv[1]);
    check(cudaSetDevice(device));
    check(eggpu_dynamic_expand_f64(nullptr,nullptr,0,0));
    for (int start: {-1,0,1,89,240})
        for (std::size_t n: {3u,15u,256u,257u,8191u,8192u,8193u,65533u})
            one(device,start,n,1023);
    for (int start: {-1,1,240}) one(device,start,(16u<<20)+3,8u<<20);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
