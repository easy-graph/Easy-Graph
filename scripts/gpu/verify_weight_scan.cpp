// Independent host oracle for SSSP endpoint, encoding and distance certificates.
#include "partitioned_weight_scan.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>

using namespace gpu_easygraph::runtime;

namespace {
std::size_t checked = 0;
void require(bool ok) {
    ++checked;
    if (!ok) throw std::logic_error("Inconsistent SSSP weight certificate");
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { ++checked; return; }
    throw std::logic_error("Invalid SSSP input was accepted");
}
SsspHostPartition row(const std::vector<double>& weights, int rank = 0) {
    SsspHostPartition p;
    p.partition_id = p.device_id = rank;
    p.owned_vertex_count = 2;
    p.owners = std::vector<int>(2, rank);
    p.local_to_global = std::vector<std::uint64_t>{2U * rank, 2U * rank + 1};
    p.offsets = std::vector<int>{0, static_cast<int>(weights.size()), static_cast<int>(weights.size())};
    p.indices = std::vector<int>(weights.size(), 1);
    p.weights = weights;
    return p;
}
void compare(const std::vector<SsspHostPartition>& parts, bool compact) {
    std::vector<std::vector<std::uint8_t>> output(parts.size());
    auto summary = sssp_scan::certify(parts, compact ? &output : nullptr);
    double peak = 0;
    std::uint64_t occurrences = 0, fractional = 0, count = 0;
    for (std::size_t r = 0; r < parts.size(); ++r) {
        const auto values = parts[r].weights.materialize();
        if (compact) require(output[r].size() == values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double value = values[i];
            if (compact && static_cast<double>(output[r][i]) != value)
                throw std::runtime_error("Encoded byte is not equal to the input");
            if (value > peak) { peak = value; occurrences = 0; }
            if (value == peak) ++occurrences;
            fractional += std::trunc(value) != value;
            ++count;
        }
    }
    require(summary.maximum == peak);
    require(summary.occurrences == occurrences);
    require(summary.fractional == fractional);
    require(summary.edges == count && summary.vector_edges <= summary.edges);
    if (count >= 1000000) {
        require(summary.workers > 0 && summary.workers <= 8);
        const char* setting = std::getenv("EGGPU_SSSP_HOST_SCAN");
        if (sssp_scan::available() && (!setting || std::string(setting) == "auto"))
            require(summary.vector_edges >= count - 64);
    }
}
} // namespace

int main() {
    std::mt19937 rng(87531);
    for (int size : {0, 1, 3, 31, 32, 33, 63, 64, 65, 129, 4097, 16387, 1048613}) {
        std::vector<double> w(size);
        compare({row(w)}, true);
        for (auto& v : w) v = rng() % 256;
        if (size) w[0] = -0.0;
        compare({row(w), row({1., 255., 7.}, 1)}, true);
        compare({row(w), row({0., 255.25, 1.}, 1)}, false);
        for (int i = 0; i < size; i += 5) w[i] /= 3.;
        if (size > 10) {
            w[1] = std::numeric_limits<double>::max();
            w[10] = std::numeric_limits<double>::denorm_min();
        }
        compare({row(w), row(w, 1)}, false);
        if (size > 256) {
            auto p = row(w);
            p.weights.apply({size - 2, 1, 2, 239}, {3., 12., 1.5, 7.}, true);
            require(p.weights.sparse());
            compare({p}, false);
        }
    }
    std::vector<std::vector<std::uint8_t>> encoded(1);
    for (const auto i : {0, 1, 2, 3, 4, 31, 32, 2047, 2048, 4095, 4096, 4097}) {
        for (const auto value : {-1., -std::numeric_limits<double>::denorm_min(),
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity(), 255.25, 256., 0.25}) {
            auto x = row(std::vector<double>(4098, 7.));
            x.weights.set(i, value);
            if (!std::isfinite(value) || value < 0) reject([&]{ sssp_scan::certify({x}); });
            else compare({x}, false);
            reject([&]{ sssp_scan::certify({x}, &encoded); });
        }
        for (const int bad : {-1, 2, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) {
            auto x = row(std::vector<double>(4098, 7.));
            x.indices.set(i, bad);
            reject([&]{ sssp_scan::certify({x}); });
            reject([&]{ sssp_scan::certify({x}, &encoded); });
        }
    }
    const auto wire = SsspWireEncoding::U32Exact;
    const auto fp64 = SsspWeightEncoding::F64;
    auto p = row(std::vector<double>(128, static_cast<double>(UINT32_MAX) - 1.));
    const auto plan = build_partitioned_sssp_plan({p}, 2, fp64, wire);
    require(plan.wire_integer_bound_certified && plan.maximum_weight_count == 128);
    require(plan.wire_distance_bound == static_cast<double>(UINT32_MAX) - 1.);
    p.weights.set(33, static_cast<double>(UINT32_MAX));
    reject([&]{ build_partitioned_sssp_plan({p}, 2, fp64, wire); });
    p.weights.set(33, 1.5);
    reject([&]{ build_partitioned_sssp_plan({p}, 2, fp64, wire); });
    // The same immutable byte column supplies compact input and the plan.
    // Editing a copy must not change either the original or a retained plan.
    for (std::size_t n : {1, 255, 256, 4095, 32768, 32769, 262145, 1048613}) {
        auto x = row(std::vector<double>(n));
        std::vector<std::uint8_t> column(n);
        for (auto& v : column) v = rng() % 256;
        column.at(0) = column.at(n - 1) = 255;
        x.weights = easygraph::egmgpu::WeightColumn::from_bytes(column);
        const auto* data = x.weights.byte_values();
        require(data && data->size() == n && data->data() != column.data());
        auto tight = build_partitioned_sssp_plan({x}, 2, SsspWeightEncoding::U8Exact, wire);
        const auto& saved = tight.partitions[0];
        require(saved.weights_u8.shares_with(*data));
        require(tight.maximum_integer_weight == 255 && tight.noninteger_weight_count == 0);
        require(tight.maximum_weight_count == static_cast<std::uint64_t>(
                    std::count(column.begin(), column.end(), 255)));
        require(tight.weight_validation_edges == n);
        std::vector<std::vector<std::uint8_t>> output(1);
        const auto material = sssp_scan::certify({x}, &output);
        require(output[0] == column && material.occurrences == tight.maximum_weight_count);
        auto expanded = build_partitioned_sssp_plan({x}, 2, fp64, wire);
        require(expanded.partitions[0].weights_u8.empty());
        require(expanded.maximum_weight_count == tight.maximum_weight_count);
        auto changed = x;
        changed.indices.set(0, -1);
        reject([&] { build_partitioned_sssp_plan({changed}, 2, fp64, wire); });
        auto shrunk = x;
        shrunk.local_to_global = std::vector<std::uint64_t>{0};
        reject([&] { sssp_scan::certify({shrunk}); });
        x.weights.set(0, 0.75);
        require(!x.weights.byte_values() && saved.weights_u8[0] == 255);
        reject([&] { build_partitioned_sssp_plan({x}, 2, SsspWeightEncoding::U8Exact, wire); });
    }
    std::cout << "checked=" << checked << " vector_capable=" << sssp_scan::available() << "\n";
}
