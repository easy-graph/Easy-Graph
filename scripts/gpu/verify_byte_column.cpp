#include "egmgpu_weight_column.h"
#include "egmgpu_sha256.h"

#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#ifdef NDEBUG
#error Run verification with assertions enabled
#endif

using easygraph::egmgpu::Sha256;
using easygraph::egmgpu::WeightColumn;
using Bytes = std::vector<std::uint8_t>;
using Values = std::vector<double>;

static bool equal(const Values& a, const Values& b) {
    return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size()*8));
}

static void compare(const WeightColumn& x, const WeightColumn& previous, const Values& values) {
    assert(x.size() == values.size() && x.payload_bytes() == 8 * values.size());
    assert(equal(x.materialize(), values));
    assert(equal(x.deep_clone().materialize(), values));
    WeightColumn control(values);
    assert(x.sha256<Sha256>() == control.sha256<Sha256>());
    std::vector<int> slots;
    std::vector<double> changes;
    x.differences(previous, values.size(), slots, changes);
    auto old = previous.materialize();
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto index = slots[i];
        assert(std::memcmp(&old[index], &changes[i], sizeof(double)));
        old[index] = changes[i];
    }
    assert(equal(old, values));
}

int main() {
    std::mt19937 gen(1985);
    std::size_t checked = 0;
    for (const std::size_t n : {0, 1, 63, 64, 65, 127, 128, 129, 2047, 2048, 2049, 8193, 65539}) {
        Bytes bytes(n);
        for (auto& elem : bytes) elem = gen() % 256;
        const Values original(bytes.begin(), bytes.end());
        const auto base = WeightColumn::from_bytes(bytes);
        assert(base.packed() == bool(n));
        const auto capacity = base.capacity_bytes();
        auto copy = base;
        assert(base.shares_with(copy));
        auto expected = original;
        for (int j = 0; j < 150; ++j) {
            const auto old = copy;
            if (n) {
                auto slot = gen() % n;
                auto val = j%4 == 0 ? -0.0 : j%4 == 1 ? original[slot] : j%4 == 2 ? 0.125 : 255.0;
                expected[slot] = val;
                copy.apply({int(slot)}, {val}, true);
                assert(!std::memcmp(&copy[slot], &val, 8));
            }
            compare(copy, old, expected);
            compare(copy, WeightColumn(original), expected);
            std::size_t a = gen() % (n + 1), b = gen() % (n + 1);
            if (b < a) std::swap(a, b);
            Values block(b - a);
            copy.copy_range(a, b-a, block.data());
            assert(equal(block, Values(expected.begin() + a, expected.begin() + b)));
            double total = 0;
            for (auto v : block) total += v;
            assert(copy.sum_range(a,b) == total);
            ++checked;
        }
        assert(base.capacity_bytes() == capacity);
        compare(base, copy, original);
        if (!n) continue;
        auto writable = base;
        writable.set(n - 1, 3.5);
        assert(!writable.shares_with(base) && writable[n - 1] == 3.5);
        assert(base[n - 1] == original[n - 1]);
        if (n >= 64) {
            auto updated = base;
            assert(!updated.apply({0}, {-0.0}, true));
            assert(updated.sparse() && updated.base_id() == base.base_id());
            assert(!updated.apply({0}, {original[0]}, true));
            assert(updated.shares_with(base));
            try { updated.apply({0, 0}, {0.1, 0.2}, true); assert(false); }
            catch (const std::invalid_argument&) {}
            assert(updated.shares_with(base));
        }
        assert(base.capacity_bytes() == capacity);
        std::array<const double*, 8> addresses{};
        std::vector<std::thread> readers;
        for (std::size_t i=0;i<addresses.size();++i) {
            readers.emplace_back([&, i] {
                auto shared = base;
                addresses[i] = shared.data();
                assert(std::memcmp(addresses[i], original.data(), 8 * n) == 0);
                assert(base.capacity_bytes() >= capacity + 8*n);
            });
        }
        for (auto& t : readers) t.join();
        for (auto p : addresses) assert(p == addresses[0]);
    }
    std::cout << checked << " byte column states checked with FP64 references\n";
}
