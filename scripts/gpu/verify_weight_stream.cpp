// Standalone little-endian binary64 stream oracle. No Python or CUDA needed.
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
#include <stdexcept>
#include <string>
#include <vector>

using namespace easygraph::egmgpu;

void require(bool ok, const char* message) {
    if (!ok) throw std::logic_error(message);
}

std::size_t check_stream(bool parallel) {
    std::mt19937 rng(497);
    std::size_t checks = 0;
    for (std::size_t n : {0, 1, 2, 253, 255, 256, 257, 32767, 32768, 32769,
                          65535, 65536, 65537, 131077, 262145, 524293}) {
        std::vector<std::uint8_t> compact(n);
        for (auto& x : compact) x = static_cast<std::uint8_t>(rng());
        const std::vector<double> base(compact.begin(), compact.end());
        const int peak = n ? *std::max_element(compact.begin(), compact.end()) : 0;
        auto trial = [&](std::vector<double> source, bool byte_file, bool is_dense,
                         int high, bool invalid) {
            std::string input, original;
            if (n) original.assign(reinterpret_cast<const char*>(source.data()), n * sizeof(double));
            Sha256 hash;
            hash.update(reinterpret_cast<const unsigned char*>(original.data()), original.size());
            const auto sha = hash.final_hex();
            if (byte_file && n) input.assign(reinterpret_cast<const char*>(compact.data()), n);
            else input = original;
            for (int fault = 0; fault <= (n ? 2 : 1); ++fault) {
                if (fault == 2) input.pop_back();
                std::istringstream in(input);
                std::vector<double> wide;
                std::vector<std::uint8_t> narrow;
                VerifiedReadTimes times;
                ++checks;
                try {
                    read_weight_stream(in, n, byte_file, fault ? std::string(64,'f') : sha,
                                       "test", times, wide, narrow, certify_host_weights, parallel);
                } catch (const std::invalid_argument&) {
                    require(!fault && invalid, "unexpected weight rejection");
                    continue;
                } catch (const std::runtime_error& error) {
                    require(fault && std::string(error.what()).find(
                            fault == 1 ? "SHA-256" : "short read") != std::string::npos,
                            "unexpected stream error");
                    continue;
                }
                require(!fault && !invalid, "accepted corrupt weight stream");
                require(times.max_u8 == high, "incorrect byte maximum");
                require(is_dense ? wide.size() == n && narrow.empty()
                                 : narrow == compact && wide.empty(), "incorrect weight storage");
                if (is_dense && n)
                    require(!std::memcmp(wide.data(), original.data(), original.size()),
                            "changed FP64 weights");
                require((parallel || !times.parallel) && times.read >= 0 && times.digest >= 0,
                        "invalid stream timing");
            }
        };
        trial(base, true, false, peak, false);
        trial(base, false, false, peak, false);
        if (!n) continue;
        for (const auto pos : {std::size_t(0), n / 2, n - 1}) {
            for (double val : {-0., std::numeric_limits<double>::denorm_min(), 1.5, 255.125,
                               256., std::numeric_limits<double>::max(), -1.,
                               -std::numeric_limits<double>::denorm_min(),
                               std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()}) {
                auto values = base;
                values[pos] = val;
                const int hi = val == 0. ? int(*std::max_element(values.begin(), values.end())) : -1;
                trial(values, false, true, hi, !std::isfinite(val) || val < 0);
            }
        }
        if (n > 32768) {
            auto values = base;
            values[0] = 0.75;
            values[n-1] = -1.;
            trial(values, false, true, -1, true);
        }
    }
    return checks;
}

int main() try {
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1 ||
        !std::numeric_limits<double>::is_iec559 || sizeof(double) != 8) return 77;
    const auto checks = check_stream(false) + check_stream(true);
    std::cout << checks << " stream checks passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
