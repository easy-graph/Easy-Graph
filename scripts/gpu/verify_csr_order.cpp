// Host-only. Compile with a C++17 compiler; no CUDA device is touched.
#include "../../cpp_easygraph/runtime/graph_order_check.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Row = std::int32_t;
using Wide = std::int64_t;

template <class Index>
bool invalid(const Row* ptr, const Index* src, int n, int first, int last) {
    for (int u = first; u < last; ++u) {
        Index prev = -1;
        for (Row i = ptr[u]; i < ptr[u + 1]; ++i) {
            if (src[i] <= prev || src[i] >= n) return true;
            prev = src[i];
        }
    }
    return false;
}

template <class Index>
static std::size_t verify() {
    std::mt19937 gen(8181);
    std::size_t count = 0;
    Row empty = 0;
    if (easygraph_order::checked_copy<Index>(&empty, nullptr, nullptr, 0, 0, 0))
        throw std::logic_error("empty slice");
    for (int n : {1, 2, 3, 5, 8, 17, 31, 63, 127, 333, 512, 8192, 16385, 26457}) {
        std::vector<Row> row(1, 0);
        std::vector<Index> ids;
        for (int u = 0; u < n; ++u) {
            int d = u == 0 || u == n - 1 ? n : (gen() % std::min(n + 1, 25));
            if (u % 4 == 2) d = 0;
            int off = gen() % (n - d + 1);
            for (int j = 0; j < d; ++j) ids.push_back(off + j);
            row.push_back(static_cast<Row>(ids.size()));
        }
        std::vector<Row> dst(ids.size() + 2);
        auto probe = [&](int a, int b) {
            std::fill(dst.begin(), dst.end(), -1);
            const bool bad = invalid(row.data(), ids.data(), n, a, b);
            const bool rejected = easygraph_order::checked_copy(
                row.data(), ids.data(), dst.data() + 1, n, a, b);
            if (bad != rejected)
                throw std::logic_error("classification " + std::to_string(n) + " range " +
                                       std::to_string(a));
            const auto first = dst.begin() + 1 + row[a];
            const auto last = dst.begin() + 1 + row[b];
            if (!bad && !std::equal(ids.begin() + row[a], ids.begin() + row[b], first))
                throw std::logic_error("copy");
            const auto untouched = [](Row v) { return v == -1; };
            if (!std::all_of(dst.begin(), first, untouched) ||
                !std::all_of(last, dst.end(), untouched))
                throw std::logic_error("write outside slice");
            ++count;
        };
        probe(0, n);
        probe(1, n);
        for (int j = 0; j < 40; ++j) {
            int a = gen() % (n + 1), b = gen() % (n + 1);
            probe(std::min(a, b), std::max(a, b));
        }
        std::vector<std::size_t> loc;
        for (int k : {0,  1,    2,    3,    4,    5,    6,    7,    8,    9,     15,   16,
                      31, 2046, 2047, 2048, 2049, 8190, 8191, 8192, 8193, 16383, 16384}) {
            if (std::size_t(k) < ids.size()) {
                loc.push_back(k);
                loc.push_back(ids.size() - 1 - k);
            }
        }
        for (int j = 0; j < 30; ++j) loc.push_back(gen() % ids.size());
        for (auto ix : loc) {
            const auto orig = ids[ix];
            for (Index v :
                 {Index(-1), Index(n), Index(0), Index(ix ? ids[ix - 1] : 1), Index(n - 1),
                  Index(std::numeric_limits<Wide>::min()), Index(4294967296LL + orig),
                  std::numeric_limits<Index>::max(), std::numeric_limits<Index>::min()}) {
                ids[ix] = v;
                probe(0, n);
            }
            ids[ix] = orig;
        }
    }
    return count;
}

int main() {
    if (!easygraph_order::available()) {
        std::puts("No NEON or AVX2 path in this build");
        return 77;
    }
    const auto count = verify<Row>() + verify<Wide>();
    std::printf("Validated %zu row ranges and malformed columns\n", count);
}
