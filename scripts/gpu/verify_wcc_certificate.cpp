// Exercise every supported private WCC verifier against the original loop.
// Inputs are domain-checked labels. Canonicality can fail at any position.
#include "egmgpu_wcc_certificate.h"
#include <algorithm>
#include <iostream>
#include <random>
#include <string>
#include <vector>
namespace wc = easygraph::egmgpu::wcc_certificate;

int main() {
    std::vector<wc::Kernel> kernels{{wc::portable, "portable"}};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (__builtin_cpu_supports("popcnt") && __builtin_cpu_supports("avx2"))
        kernels.push_back({wc::gather4, "avx2"});
    if (__builtin_cpu_supports("popcnt") && __builtin_cpu_supports("avx512f"))
        kernels.push_back({wc::gather8, "avx512f"});
#endif
    if (wc::select(2048, "scalar").check != wc::scalar ||
        wc::select(2048, nullptr).check != kernels.back().check ||
        wc::select(std::uint64_t(1) << 31, "auto").check != wc::portable ||
        wc::select(std::uint64_t(1) << 53, "auto").check != wc::portable)
        throw std::runtime_error("invalid dispatch for dense label domain");
    bool rejected = false;
    try { wc::select(128, "unchecked"); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("unsupported scan allowed");

    std::mt19937 engine(381);
    std::uint64_t calls = 0;
    auto check = [&](const std::vector<double>& a, std::size_t begin, std::size_t end) {
        const auto expected = wc::scalar(a.data(), begin, end);
        for (const auto& kernel : kernels) {
            const auto observed = kernel.check(a.data(), begin, end);
            if (observed != expected)
                throw std::runtime_error(std::string(kernel.name) + " incorrect noncanonical count");
            ++calls;
        }
    };
    for (std::size_t n = 0; n < 258; ++n) {
        std::vector<double> a(n);
        for (std::size_t i = 0; i < n; ++i) a[i] = i;
        check(a, 0, n);
        if (!n) continue;
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = n - 1; // idempotent, but points forward unless i is last
            check(a, 0, n);
            a[i] = i;
        }
        std::fill(a.begin(), a.end(), 0.);
        if (n > 1) {
            for (std::size_t i = 2; i < n; ++i) {
                a[i] = 1.; // lower label does not point at itself
                check(a, 0, n);
                a[i] = 0.;
            }
        }
        for (std::size_t r = 0; r < 16; ++r) {
            for (std::size_t i = 0; i < n; ++i) a[i] = engine() % n;
            const auto split = engine() % (n + 1);
            check(a, 0, split);
            check(a, split, n);
            check(a, 0, n);
        }
    }
    // Non-contiguous roots and references crossing both boundaries.
    std::vector<double> large(1000003);
    for (std::size_t i = 0; i < large.size(); ++i) large[i] = engine() % large.size();
    for (std::size_t first = 0; first < large.size(); first += 1999)
        check(large, first, std::min(first + 1999, large.size()));
    std::cout << "verified " << calls << " slices across";
    for (const auto& kernel : kernels) std::cout << ' ' << kernel.name;
    std::cout << '\n';
}
