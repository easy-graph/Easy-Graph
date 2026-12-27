// CPU-only adversarial checks for verified file reads and exact numeric admission.
#include "egmgpu_verified_stream.h"
#include "egmgpu_host_weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>

using namespace easygraph::egmgpu;

void require(bool yes, const char* message) {
    if (!yes) throw std::runtime_error(message);
}

template<class T>
void one(std::size_t size, bool parallel, std::mt19937& gen) {
    std::string bytes(size * sizeof(T), '\0');
    for (auto& c : bytes) c = static_cast<char>(gen() % 256);
    Sha256 hash;
    hash.update(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
    const auto expected = hash.final_hex();
    auto test = [&](std::size_t length, bool damage) {
        std::istringstream input(bytes.substr(0, length), std::ios::binary);
        VerifiedReadTimes detail;
        auto mismatch = expected;
        if (damage) mismatch[13] = expected[13] == '0' ? '1' : '0';
        try {
            auto output = read_verified<T>(input, size, parallel, mismatch, "cost", detail);
            require(!damage && length == bytes.size(), "bad input accepted");
            require(output.size() == size && (!size ||
                std::memcmp(output.data(), bytes.data(), bytes.size()) == 0), "value mismatch");
            require(detail.reserve >= 0 && detail.read >= 0 && detail.digest >= 0, "negative time");
            require(parallel || !detail.parallel, "unexpected worker");
        } catch (const std::runtime_error& e) {
            if (length < bytes.size() && std::string(e.what()) == "short read from cost") return;
            if (damage && std::string(e.what()) == "cost SHA-256 changed after validation") return;
            throw;
        }
    };
    test(bytes.size(), false);
    test(bytes.size(), true);
    if (size) test(bytes.size() - 1, false);
}

int reference(const std::vector<double>& a) {
    int result = 0;
    for (double x : a) {
        if (!std::isfinite(x) || x < 0) return -2;
        if (x > 255 || std::floor(x) != x) result = -1;
        else if (result >= 0) result = std::max(result, static_cast<int>(x));
    }
    return result;
}

void check(const std::vector<double>& values) {
    int actual = -2;
    try {
        actual = certify_host_weights(values.data(), values.size(), "cost");
    } catch (const std::invalid_argument&) {}
    require(reference(values) == actual, "weight certificate mismatch");
}

void check_chunks(bool parallel) {
    // A 1 MiB stream block contains 131072 doubles. A byte certificate
    // must cover every block, even when a large value occurs in the first.
    const std::size_t block = (1U << 20) / sizeof(double);
    std::vector<double> v(2 * block + 3, 0.);
    auto run = [&](int expected, bool damage, bool truncate) {
        std::string bytes(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(double));
        Sha256 hash;
        hash.update(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
        auto id = hash.final_hex();
        if (damage) id[4] = id[4] == '0' ? '1' : '0';
        if (truncate) bytes.pop_back();
        std::istringstream input(bytes, std::ios::binary);
        VerifiedReadTimes times;
        try {
            auto out = read_verified<double>(
                input, v.size(), parallel, id, "test weights", times, true,
                false, certify_host_weights);
            require(!damage && !truncate && expected != -2, "accepted corrupt weights");
            require(times.max_u8 == expected, "incorrect streamed maximum");
            require(!std::memcmp(out.data(), bytes.data(), bytes.size()), "changed bytes");
        } catch (const std::invalid_argument& e) {
            if (!damage && !truncate && expected == -2 &&
                std::string(e.what()) == "Weights must be finite nonnegative f64") return;
            throw;
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            if (truncate && what == "short read from test weights") return;
            if (!truncate && damage && what == "test weights SHA-256 changed after validation")
                return;
            throw;
        }
    };
    v[0] = -0.;
    v.back() = 251.;
    run(251, false, false);
    v[block - 1] = 255.;
    run(255, false, false);
    v[block] = 255.5;
    run(-1, false, false);
    v.back() = std::numeric_limits<double>::infinity();
    run(-2, false, false);
    v[0] = -1.;
    run(-2, true, false);
    run(-2, true, true);
    run(-2, false, true);
}

int main() {
    std::mt19937 gen(500937);
    for (bool parallel : {false, true}) {
        check_chunks(parallel);
        for (std::size_t n : {0, 1, 7, 8, 31, 32, 63, 64, 65, 1007, 262143, 262144, 262145, 723319}) {
            one<std::uint32_t>(n, parallel, gen);
            one<double>(n, parallel, gen);
        }
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double small = std::numeric_limits<double>::denorm_min();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check({});
    for (int j = 0; j <= 255; ++j) {
        std::vector<double> v(256 + (j % 4), 0.);
        v[j] = j;
        check(v);
        v.back() = std::nextafter(double(j), inf);
        check(v);
    }
    for (double x : {-0., 0., small, -small, inf, -inf, nan, 256., -5., 0.5, 0.25, 22.25, 255.5}) {
        for (int j : {0, 1, 2, 3, 159, 249, 255, 256, 257, 258}) {
            std::vector<double> v(259, 18.);
            v[j] = x;
            check(v);
            v[0] = .4;
            check(v);
        }
    }
    std::mt19937_64 random(11832);
    for (int t = 0; t < 50000; ++t) {
        std::vector<double> v(t % 2 ? 257 + (t % 13) : t % 255, 11.);
        if (!v.empty()) {
            for (int j = 0; j <= t % 3; ++j) {
                const auto raw = random();
                std::memcpy(&v[gen() % v.size()], &raw, sizeof(double));
            }
        }
        check(v);
    }
    std::cout << "PASS stream sizes and corruption, 50000 random weight vectors, all byte maxima\n";
}
