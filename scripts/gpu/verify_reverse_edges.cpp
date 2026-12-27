// Compare complete reverse-edge validation with graphs of known degree.
// Build in C++11. Enable OpenMP to exercise actual parallel ownership.
#ifdef NDEBUG
#error Run this verifier with assertions enabled
#endif

#include "graph_symmetry.h"
#include <cassert>
#include <climits>
#include <iostream>
#include <numeric>

namespace {
using namespace easygraph_symmetry;
using Byte = std::uint8_t;

struct Fixture {
    int n, degree;
    std::vector<Offset> row, col;
    std::vector<Byte> weights;

    explicit Fixture(int n, int d, bool far)
        : n(n), degree(d), row(n + 1), col(n * d), weights(n * d) {
        for (Offset u = 0; u < n; ++u) {
            row[u] = u * d;
            auto* neighbors = col.data() + row[u];
            for (int k = 0; k < d / 2; ++k) {
                const int step = far ? 1 + k * (n / (d + 1)) : 1 + k;
                neighbors[2 * k] = (u + step) % n;
                neighbors[2 * k + 1] = (u - step + n) % n;
            }
            if (d & 1) neighbors[d - 1] = u;
            std::sort(neighbors, neighbors + d);
            for (int k = 0; k < d; ++k)
                weights[row[u] + k] = static_cast<Byte>(u + neighbors[k]);
        }
        row[n] = n * d;
    }

    void verify(const Summary& result) const {
        const Index loops = (degree & 1) ? n : 0;
        const Index counted = degree + (degree & 1);
        assert(result.error == ok && result.first == 0 && result.loops == loops);
        assert(result.squares == counted * counted * n && result.maximum == counted);
    }

    template<bool Weighted>
    bool visit(int workers, bool tiled) const {
        const auto* w = Weighted ? weights.data() : nullptr;
        if (!tiled) {
            auto answer = check(row.data(), col.data(), w, n, workers);
            if (answer.error == ok) verify(answer);
            return answer.error == ok;
        }
        // Force a partial bucket and a source-window boundary even on a
        // graph that would select another layout under automatic dispatch.
        std::vector<Offset> cursor(row.begin(), row.end() - 1);
        Summary answer;
        for (int i = 0; i < workers; ++i) {
            const Offset lo = Index(n) * i / workers, hi = Index(n) * (i + 1) / workers;
            Summary partial;
            if (bucketed<Weighted>(partial, row.data(), col.data(), w, n, lo, hi,
                                   cursor.data(), workers) != ok)
                return false;
            answer.squares += partial.squares;
            answer.maximum = std::max(answer.maximum, partial.maximum);
            if (answer.first < 0) answer.first = partial.first;
            answer.loops += partial.loops;
        }
        verify(answer);
        return true;
    }

    int exercise(bool tiled = false) {
        int tests = 0;
        for (int workers : {1, 3}) {
            assert(visit<false>(workers, tiled));
            assert(visit<true>(workers, tiled));
            auto place = row[n - 1];
            assert(col[place] != n - 1);
            weights[place] ^= 127;
            assert(!visit<true>(workers, tiled));
            assert(visit<false>(workers, tiled));
            weights[place] ^= 127;
            tests += 4;
            const auto position = row[n / 2];
            const auto prior = col[position];
            for (Offset value : {Offset(-1), Offset(n), Offset(INT_MAX), col[position + 1]}) {
                col[position] = value;
                assert(!visit<true>(workers, tiled));
                ++tests;
            }
            col[position] = prior;
            row[n] -= 1 + (degree & 1);
            assert(!visit<false>(workers, tiled));
            row[n] += 1 + (degree & 1);
            ++tests;
        }
        return tests;
    }
};
}  // namespace

int main() {
    int tests = 0;
    {
        Fixture graph((1 << 18) + 37, 51, true);
        assert(choose(graph.row.data(), graph.col.data(), graph.n) == Strategy::tiled);
        tests += graph.exercise();
    }
    tests += Fixture((1 << 20) + 257, 6, true).exercise(true);
    tests += Fixture((1 << 18) + 1, 4, false).exercise();
    {
        // Two independent matchings. Half the edges are long, and all
        // four labels within a component have the same degree.
        Fixture graph((1 << 22) + 4, 2, false);
        for (int u = 0; u < graph.n; ++u) {
            auto* c = graph.col.data() + 2 * u;
            c[0] = u ^ 1;
            c[1] = (u + graph.n / 2) % graph.n;
            if (c[1] < c[0]) std::swap(c[0], c[1]);
            for (int k = 0; k < 2; ++k)
                graph.weights[2 * u + k] = static_cast<Byte>(u + c[k]);
        }
        tests += graph.exercise();
    }
    assert(tests == 72);
    std::cout << tests << " reverse-edge checks passed\n";
}
