"""Exercise the paired CSR transpose without requiring a CUDA driver."""

import os
import shutil
import subprocess

from pathlib import Path

import pytest


_PROGRAM = r"""
#include "partitioned_pagerank_reference.h"
#include "pagerank_transpose_policy.h"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
using namespace gpu_easygraph::runtime;
using Input = std::vector<PageRankOutgoingPartition>;

void require(bool x) {
    if (!x) throw std::runtime_error("transpose mismatch");
}

void check(Input graph, bool fast, bool materialize) {
    const auto n = graph[0].owned_vertex_count + graph[1].owned_vertex_count;
    setenv("EGGPU_PAGERANK_PAIR_TRANSPOSE", "0", 1);
    auto reference = build_destination_owned_page_rank_packed(graph, n, materialize);
    setenv("EGGPU_PAGERANK_PAIR_TRANSPOSE", "1", 1);
    PackedRouteTransposeTimings timing;
    auto result = build_destination_owned_page_rank_packed(graph, n, materialize, &timing);
    require(timing.pair_cursors == fast);
    require(result.size() == reference.size());
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto& a = result[i];
        const auto& b = reference[i];
        require(a.device_id == b.device_id && a.partition_id == b.partition_id);
        require(a.incoming_offsets == b.incoming_offsets);
        require(a.incoming_sources == b.incoming_sources);
        require(a.incoming_weights == b.incoming_weights);
        require(a.local_to_global == b.local_to_global);
        require(a.owners == b.owners);
        require(a.owned_out_weight == b.owned_out_weight);
    }
    validate_page_rank_partitions(result, n);
}

void reject(const Input& graph) {
    try {
        (void)build_destination_owned_page_rank_packed(graph,
            graph[0].owned_vertex_count + graph[1].owned_vertex_count, true);
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input accepted");
}

void check_lifetime() {
    // Try the optimized path, a canonical transpose and the symmetric shortcut.
    // Release all input columns before validating the retained metadata.
    std::vector<PageRankHostPartition> whole, general, symmetric;
    {
        Input sources = {{0, 0, 4, {0, 2, 4, 5, 5}, {0, 1, 0, 2, 1},
                          {1., 3., 3., 2., 2.}, {0, 1, 2, 3}, {0, 0, 0, 0}}};
        const auto views = page_rank_outgoing_views(sources);
        require(views[0].outgoing_weights.data() == sources[0].outgoing_weights.data());
        require(views[0].outgoing_offsets.data() == sources[0].outgoing_offsets.data());
        require(views[0].outgoing_destinations.data() == sources[0].outgoing_destinations.data());
        whole = build_whole_contiguous_page_rank_borrowed(views, 4, false);
        general = build_destination_owned_page_rank_borrowed(views, 4, false);
        symmetric = reuse_symmetric_page_rank_view_borrowed(views, false);
        require(sources[0].outgoing_weights.size() == 5);
        sources[0].outgoing_weights[0] = 777.;
        sources[0].outgoing_destinations[1] = 3;
    }
    for (auto p : {&whole, &general, &symmetric}) {
        validate_page_rank_partitions(*p, 4);
        const auto& row = p->at(0);
        require(row.incoming_offsets == std::vector<int>({0,2,4,5,5}));
        require(row.incoming_sources == std::vector<int>({0,1,0,2,1}));
        require(row.incoming_weights == std::vector<double>({1.,3.,3.,2.,2.}));
        require(row.owned_out_weight == std::vector<double>({4.,5.,2.,0.}));
    }
}

void check_policy() {
    const std::uint64_t mib = 1ULL << 20;
    auto upper = std::numeric_limits<std::uint64_t>::max();
    require(auto_transpose_allowance(128 * mib, upper) == 0);
    require(auto_transpose_allowance(2048 * mib, upper) == 1536 * mib);
    require(auto_transpose_allowance(8192 * mib, upper) == 7168 * mib);
    require(auto_transpose_allowance(8192 * mib, 1501) == 1501);
    require(auto_transpose_allowance(upper, upper) == upper - upper / 8);
    require(auto_transpose_limit(nullptr) == upper);
    require(auto_transpose_limit("18446744073709551615") == upper);
    require(auto_transpose_limit("0") == 0);
    require(auto_transpose_limit("017") == 17);
    require(!auto_transpose_candidate(mib, upper));
    require(!auto_transpose_candidate(upper, 64 * mib));
    require(!auto_transpose_candidate(4096, 5000));
    require(auto_transpose_candidate(4 * mib, 64 * mib));
    for (const char* bad : {"", "-1", "0x10", "3M", " ", "+1", "18446744073709551616"}) {
        bool caught = false;
        try { auto_transpose_limit(bad); }
        catch (const std::invalid_argument&) { caught = true; }
        require(caught);
    }
}

int main() {
    check_policy();
    check_lifetime();
    std::mt19937 rng(1412);
    for (int i = 0; i <= 128; ++i) {
        const int n = i == 128 ? 20000 : 12 + rng()%80;
        Input inputs(2);
        const int split = i == 0 ? 0 : n/2;
        for (int d = 0; d < 2; ++d) {
            auto& p = inputs[d];
            p.device_id = 1-d;
            p.partition_id = d;
            p.owned_vertex_count = d ? n-split : split;
            p.outgoing_offsets.push_back(0);
            if (!p.owned_vertex_count) continue;
            for (int own : {d, 1-d}) for (int j = 0; j < n; ++j) {
                const int rank = (n%2 == 0 && i%3 == 1) ? j%2 : int(j>=split);
                if (rank != own) continue;
                p.local_to_global.push_back(j);
                p.owners.push_back(rank);
            }
            const int owned = static_cast<int>(p.owned_vertex_count);
            for (int j = 0; j < owned; ++j) {
                const int count = i == 128 ? 32 : (i==7 ? 0 : rng()%11);
                for (int k = 0; k < count; ++k) {
                    const int col = (i%8==1 && d==1) ? rng()%owned : rng()%n;
                    p.outgoing_destinations.push_back(col);
                    if (i%2==0 || i%7==0) p.outgoing_weights.push_back((rng()%13)*0.125);
                }
                p.outgoing_offsets.push_back(static_cast<int>(p.outgoing_destinations.size()));
            }
        }
        check(inputs, true, i%3==0);
        if (i == 10) {
            auto bad = inputs;
            bad[0].outgoing_destinations[0] = -1;
            reject(bad);
            bad[0].outgoing_destinations[0] = n;
            reject(bad);
            bad = inputs;
            bad[1].outgoing_weights[0] = -0.1;
            reject(bad);
            bad[1].outgoing_weights[0] = std::numeric_limits<double>::quiet_NaN();
            reject(bad);
            std::swap(inputs[0].local_to_global[n-1], inputs[0].local_to_global[n-2]);
            check(inputs, false, true);
        }
    }
}
"""


def test_exact_transpose_and_input_validation(tmp_path):
    cxx = shutil.which("c++")
    if not cxx or os.name != "posix":
        pytest.skip("POSIX C++ compiler required")
    root = next(
        p for p in Path(__file__).resolve().parents if (p / "gpu_easygraph").is_dir()
    )
    folder = root / "gpu_easygraph" / "runtime"
    source = tmp_path / "transpose.cpp"
    exe = tmp_path / "transpose"
    source.write_text(_PROGRAM, encoding="utf-8")
    subprocess.run(
        [
            cxx,
            "-std=c++11",
            "-O2",
            "-pthread",
            "-I",
            str(folder),
            str(source),
            str(folder / "partitioned_pagerank_reference.cpp"),
            "-o",
            str(exe),
        ],
        timeout=120,
        check=True,
    )
    subprocess.run(
        [str(exe)],
        env=dict(os.environ, OMP_NUM_THREADS="2"),
        timeout=45,
        check=True,
        cwd=tmp_path,
    )
