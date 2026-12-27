// Compare the exact owner and local ID of every halo entry, without CUDA.
#include "pagerank_halo_map.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace gpu_easygraph::runtime;
using Parts = std::vector<PageRankHostPartition>;
using Index = std::uint64_t;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Unexpected PageRank halo mapping");
}

static void invalid(const Parts& p, int rank) {
    try {
        build_page_rank_halo_map(p, rank, PageRankOwnerIndex(p));
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("Accepted invalid PageRank owner");
}

static Parts make(int k, int n, bool stripes, std::mt19937& gen) {
    Parts p(k);
    std::map<Index, int> owner;
    for (int i = 0; i < n; ++i) {
        const int rank = stripes ? int(gen() % k) : (i * k / n);
        const Index id = (Index(1) << 40) + (stripes ? i * 3 : i);
        p[rank].local_to_global.push_back(id);
        p[rank].owners.push_back(rank);
        owner.emplace(id, rank);
    }
    for (int rank = 0; rank < k; ++rank) {
        auto& part = p[rank];
        part.owned_vertex_count = part.local_to_global.size();
        std::vector<Index> halo;
        for (const auto& pair : owner)
            if (pair.second != rank && (gen() & 3U)) halo.push_back(pair.first);
        // Fixed permutations across libc++ and libstdc++.
        for (auto i = halo.size(); i > 1; --i)
            std::swap(halo[i-1], halo[gen() % i]);
        for (Index id : halo) {
            part.local_to_global.push_back(id);
            part.owners.push_back(owner.at(id));
        }
    }
    return p;
}

static std::size_t validate(const Parts& parts) {
    std::map<Index, std::pair<int, int>> table;
    for (std::size_t k = 0; k < parts.size(); ++k) {
        const auto& p = parts[k];
        for (std::size_t i = 0; i < p.owned_vertex_count; ++i)
            check(table.emplace(p.local_to_global[i], std::make_pair(int(k), int(i))).second);
    }
    PageRankOwnerIndex hints(parts);
    std::size_t checked = 0;
    for (std::size_t rank = 0; rank < parts.size(); ++rank) {
        const auto& part = parts[rank];
        auto plan = build_page_rank_halo_map(parts, rank, hints);
        std::size_t i = 0;
        check(plan.offsets.size() == parts.size()+1);
        for (std::size_t owner = 0; owner < parts.size(); ++owner) {
            check(plan.offsets[owner] == i);
            for (auto j = part.owned_vertex_count; j < part.local_to_global.size(); ++j) {
                const auto ref = table.at(part.local_to_global[j]);
                if (ref.first != int(owner)) continue;
                check(plan.source.at(i) == ref.second && plan.destination.at(i) == int(j));
                ++i;
            }
        }
        check(plan.offsets.back() == i && plan.destination.size() == i &&
              plan.source.size() == i && i + part.owned_vertex_count == part.local_to_global.size());
        checked += i;
    }
    return checked;
}

int main() {
    std::mt19937 gen(4121601);
    for (int k = 1; k <= 8; ++k) {
        for (bool stripes : {false, true}) {
            std::size_t cases = 0, checked = 0;
            for (int n : {0, 1, 7, 31, 33, 321, 4099}) {
                for (int iteration = 0; iteration < 12; ++iteration) {
                    auto parts = make(k, n, stripes, gen);
                    checked += validate(parts);
                    ++cases;
                }
            }
            std::cout << "{\"partitions\":" << k << ",\"stripes\":" << int(stripes)
                      << ",\"cases\":" << cases << ",\"entries\":" << checked << "}\n";
        }
    }
    Parts bad(2);
    bad[0].owned_vertex_count = 1;
    bad[0].local_to_global = {1, 32};
    bad[0].owners = {0, 1};
    bad[1].owned_vertex_count = 1;
    bad[1].local_to_global = {32};
    bad[1].owners = {1};
    check(validate(bad) == 1);
    for (int i : {-1, 0, 2}) {
        bad[0].owners.back() = i;
        invalid(bad, 0);
    }
    bad[0].owners.back() = 1;
    bad[0].local_to_global.back() = 33;
    invalid(bad, 0);
    bad[1].owned_vertex_count = 2;
    invalid(bad, 0);
    bad[0].owners.clear();
    invalid(bad, 0);
}
