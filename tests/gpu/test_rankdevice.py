"""PageRank transitions, halo ordering and convergence on small exact graphs."""

import os
import shutil
import subprocess

from pathlib import Path

import numpy as np
import pytest


_HOST = r"""
#include "runtime/pagerank_halo_map.h"
#include "functions/partitioned/pagerank_weights.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace gpu_easygraph::runtime;
using namespace gpu_easygraph::partitioned;
using Inputs = std::vector<PageRankOutgoingPartition>;
using Pull = std::vector<PageRankHostPartition>;

void near(double x, double y) {
    assert(std::abs(x - y) < 2e-15);
}

void check(const Pull& pull) {
    validate_page_rank_partitions(pull, 6);
    const PageRankOwnerIndex index(pull);
    double total[6] = {}, transition[6][6] = {};
    int edges = 0, halo = 0;
    for (const auto& p : pull)
        for (std::size_t u = 0; u < p.owned_vertex_count; ++u)
            total[p.local_to_global[u]] = p.owned_out_weight[u];
    for (const auto& p : pull) {
        const auto map = build_page_rank_halo_map(pull, p.partition_id, index);
        const auto& ids = p.local_to_global;
        assert(std::is_sorted(ids.begin() + p.owned_vertex_count, ids.end()));
        for (std::size_t d = 0; d < pull.size(); ++d) {
            for (auto i = map.offsets[d]; i < map.offsets[d+1]; ++i) {
                assert(pull[d].local_to_global[map.source[i]] == ids[map.destination[i]]);
                ++halo;
            }
        }
        for (std::size_t row = 0; row < p.owned_vertex_count; ++row) {
            for (int k = p.incoming_offsets[row]; k < p.incoming_offsets[row+1]; ++k) {
                const auto u = ids[p.incoming_sources[k]], v = ids[row];
                const double w = p.incoming_weights[k];
                if (total[u]) {
                    const auto share = page_rank_contribution(.375, total[u]);
                    const auto term = page_rank_weighted_term(share, w);
                    transition[u][v] += term / .375;
                } else assert(w == 0.);
                ++edges;
            }
        }
    }
    assert(edges == 7 && total[3] == 0. && total[5] == 0.);
    near(transition[0][2], .25);
    near(transition[0][4], .75);
    near(transition[1][2], 2./3);
    near(transition[1][4], 1./3);
    near(transition[2][0], 1.);
    near(transition[4][2], 1.);

    PartitionedPageRankOptions op;
    op.alpha = .6;
    op.tolerance = 1e-15;
    op.max_iterations = 1;
    const auto first = partitioned_page_rank_reference(pull, 6, op);
    assert(!first.converged && first.iterations == 1);
    const double expected[] = {.2, .1, 7./24, .1, 5./24, .1};
    for (int i = 0; i < 6; ++i) near(first.values.at(i), expected[i]);
    near(first.residual, .4);

    op.max_iterations = 200;
    const auto final = partitioned_page_rank_reference(pull, 6, op);
    assert(final.converged && final.residual <= 6 * op.tolerance);
    assert(final.logical_halo_values == std::uint64_t(halo) * final.iterations);
    const auto& x = final.values;
    const double base = (.4 + .6 * (x[3] + x[5])) / 6;
    near(x[1], base);
    near(x[3], base);
    near(x[5], base);
    near(x[0], base + .6 * x[2]);
    near(x[2], base + .6 * (x[0]/4 + 2*x[1]/3 + x[4]));
    near(x[4], base + .6 * (3*x[0]/4 + x[1]/3));
}

int main() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double high = std::numeric_limits<double>::max();
    const double huge = std::ldexp(1., 1023);
    const Inputs overflow = {{0,0,2,{0,2,2},{0,1},{huge,huge},{0,1},{0,0}}};
    const auto raw = build_whole_contiguous_page_rank(overflow, 2);
    assert(std::memcmp(raw[0].incoming_weights.data(), overflow[0].outgoing_weights.data(),
                       2 * sizeof(double)) == 0);
    const auto balanced = partitioned_page_rank_reference(raw, 2);
    assert(balanced.converged && balanced.iterations == 1 && balanced.residual == 0.);
    assert(balanced.values == std::vector<double>({.5,.5}));

    PartitionedPageRankOptions boundary;
    boundary.alpha = .875;
    boundary.tolerance = .109375;
    boundary.max_iterations = 2;
    for (int exponent : {1016, 504, -1074}) {
        const double s = std::ldexp(1., exponent);
        const Inputs graph = {{0,0,2,{0,2,3},{0,1,1},{147*s,49*s,1.},{0,1},{0,0}}};
        const auto parts = build_whole_contiguous_page_rank(graph, 2);
        const auto exact = partitioned_page_rank_reference(parts, 2, boundary);
        assert(exact.converged && exact.iterations == 1 && exact.residual == .21875);
        assert(exact.values == std::vector<double>({.390625,.609375}));
        const auto share = page_rank_contribution(.5, parts[0].owned_out_weight[0]);
        assert(page_rank_weighted_term(share, 147*s) == .375);
        assert(page_rank_weighted_term(share, 49*s) == .125);
    }
    for (double w : {tiny, 1e-310, 4e-309, 1., high}) {
        Inputs ring = {{0, 0, 1, {0,1}, {1}, {w}, {0,1}, {0,1}},
                       {1, 1, 1, {0,1}, {1}, {w}, {1,0}, {1,0}}};
        for (const auto& p : {build_destination_owned_page_rank_packed(ring, 2),
                              reuse_symmetric_page_rank_view(ring)}) {
            const auto r = partitioned_page_rank_reference(p, 2);
            assert(r.converged && r.iterations == 1 && r.residual == 0.);
            assert(r.values == std::vector<double>({.5,.5}));
        }
        // Exercise the actual device arithmetic on the host, including a
        // seed whose unscaled quotient underflows for a very large row.
        for (double seed : {0., tiny, 1e-250, 1e-20, .5, 1.}) {
            const auto share = page_rank_contribution(seed, w);
            assert(std::isfinite(share));
            assert(page_rank_weighted_term(share, 0.) == 0.);
            const auto value = page_rank_weighted_term(share, w);
            assert(std::abs(value - seed) <= 3e-16 * seed);
        }
    }

    // Same seven arcs with contiguous, paired and interleaved ownership.
    const Inputs all = {{0,0,6,{0,2,4,5,6,7,7},{2,4,2,4,0,2,2},
        {tiny,3*tiny,high,high/2,high,0.,4e-309},{0,1,2,3,4,5},{0,0,0,0,0,0}}};
    check(build_whole_contiguous_page_rank(all, 6));
    for (int layout : {2,3,-3}) {
        const int count = std::abs(layout);
        Inputs parts(count);
        auto owner = [=](int u) { return layout < 0 ? u % count : u * count / 6; };
        for (int d = 0; d < count; ++d) {
            auto& p = parts[d];
            p.partition_id = d;
            p.device_id = count - 1 - d;
            p.owned_vertex_count = 6 / count;
            auto& ids = p.local_to_global;
            for (bool local : {true,false})
                for (int u = 0; u < 6; ++u)
                    if ((owner(u) == d) == local) {
                        ids.push_back(u);
                        p.owners.push_back(owner(u));
                    }
            p.outgoing_offsets.push_back(0);
            for (std::size_t i = 0; i < p.owned_vertex_count; ++i) {
                const auto u = ids[i];
                for (int j = all[0].outgoing_offsets[u]; j < all[0].outgoing_offsets[u+1]; ++j) {
                    const auto v = all[0].outgoing_destinations[j];
                    p.outgoing_destinations.push_back(std::find(ids.begin(), ids.end(), v) - ids.begin());
                    p.outgoing_weights.push_back(all[0].outgoing_weights[j]);
                }
                p.outgoing_offsets.push_back(p.outgoing_destinations.size());
            }
        }
        check(build_destination_owned_page_rank(parts, 6));
        PackedRouteTransposeTimings stats;
        check(build_destination_owned_page_rank_packed(parts, 6, false, &stats));
        assert(stats.scatter_temporary_payload_bytes < stats.packed_boundary_peak_temporary_payload_bytes);
        assert(stats.packed_boundary_peak_temporary_payload_bytes <= stats.temporary_payload_upper_bound_bytes);
    }
    const Inputs loops = {{0,0,2,{0,1,2},{1,1},{},{0,1},{0,0}}};
    PartitionedPageRankOptions op;
    op.alpha = .5;
    op.tolerance = .25;
    op.max_iterations = 1;
    const auto r = partitioned_page_rank_reference(build_whole_contiguous_page_rank(loops, 2, false), 2, op);
    assert(r.converged && r.residual == .5 && r.values == std::vector<double>({.25,.75}));
}
"""


def test_partitioned_transitions_and_residual(tmp_path):
    compiler = shutil.which("cl" if os.name == "nt" else "c++")
    if compiler is None:
        pytest.skip("Requires a C++ compiler")
    root = Path(__file__).resolve().parents[2] / "gpu_easygraph"
    reference = root / "runtime" / "partitioned_pagerank_reference.cpp"
    source = tmp_path / "rank.cpp"
    source.write_text(_HOST, encoding="utf-8")
    if os.name == "nt":
        exe = tmp_path / "rank.exe"
        command = [
            compiler,
            "/EHsc",
            "/O2",
            f"/I{root}",
            str(source),
            str(reference),
            f"/Fe{exe}",
        ]
    else:
        exe = tmp_path / "rank"
        command = [
            compiler,
            "-std=c++11",
            "-O2",
            "-pthread",
            "-I",
            str(root),
            str(source),
            str(reference),
            "-o",
            str(exe),
        ]
    subprocess.run(command, cwd=tmp_path, check=True, timeout=120)
    subprocess.run([str(exe)], cwd=tmp_path, check=True, timeout=30)


@pytest.fixture
def native_gpu(monkeypatch):
    import easygraph as eg

    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_partitioned_pagerank") or not eg.gpu.info().devices:
        pytest.skip("Requires a native CUDA worker")
    monkeypatch.setenv("EGGPU_COMM_BACKEND", "host_staging")
    return eg.gpu


@pytest.mark.gpu
def test_native_rank_stopping_boundary(native_gpu):
    gpu = native_gpu
    inputs = {}
    for exponent in (1016, 0, -1074):
        s = 2.0**exponent
        key = f"rank{exponent}"
        inputs[key] = gpu.from_csr(
            [0, 2, 3], [0, 1, 1], [147 * s, 49 * s, 1.0]
        ).prepare(graph_id=key)
    with gpu.Session.native(inputs, devices=(0,)) as session:
        for key in inputs:
            result = session.query(
                key,
                "weighted_pr",
                {"alpha": 0.875, "tolerance_l1": 0.21875, "max_iter": 2},
            )
            assert result.backend_metrics["iterations"] == 1
            assert result.backend_metrics["residual"] == 0.21875
            np.testing.assert_array_equal(result.values, [0.390625, 0.609375])
            below = float(np.nextafter(0.21875, 0.0))
            result = session.query(
                key,
                "weighted_pr",
                {"alpha": 0.875, "tolerance_l1": below, "max_iter": 2},
            )
            assert result.backend_metrics["iterations"] == 2
            np.testing.assert_allclose(
                result.values, [0.31884765625, 0.68115234375], rtol=0, atol=2e-16
            )


@pytest.mark.gpu
def test_initial_overflow_snapshot_keeps_f64_bits(native_gpu):
    gpu = native_gpu
    # The small sibling rounds to zero in the private PageRank projection.
    weights = np.array([2.0**1023, 2.0**1023, 2.0**-1074, 1.0])
    graph = gpu.from_csr([0, 3, 4, 4], [0, 1, 2, 0], weights).prepare()
    with gpu.Session.native({"g": graph}, devices=(0,)) as session:
        session.query("g", "sssp", {"source": 1})
        session.query("g", "weighted_pr")
        with session.snapshot_lease("g") as reader:
            views = {
                v["algorithm"]: v["values"] for v in reader.read_weights()["per_view"]
            }
            for name, expected in (
                ("sssp", weights),
                ("weighted_pr", weights[[0, 3, 1, 2]]),
            ):
                np.testing.assert_array_equal(
                    views[name].view("u8"), expected.view("u8")
                )


@pytest.mark.gpu
def test_whole_transpose_reuses_both_digests(native_gpu, monkeypatch):
    monkeypatch.setenv("EGMGPU_PAGERANK_VIEW", "transpose")
    monkeypatch.setenv("EGMGPU_PAGERANK_HOST_TRANSPOSE", "auto")
    monkeypatch.setenv("EGMGPU_PAGERANK_TRANSPOSE_ENGINE", "cusparse")
    monkeypatch.setenv("EGGPU_PAGERANK_AUTO_TRANSPOSE_LIMIT_BYTES", str(1 << 30))
    for column in ("INDEX", "BLOCK", "DEVICE"):
        monkeypatch.setenv(f"EGGPU_PAGERANK_{column}_DIGEST", "1")
    # The index digest starts at 16 MiB. Only one row requires scaling.
    n = 2048
    offsets = np.arange(n + 1, dtype=np.int32) * n
    indices = np.tile(np.arange(n, dtype=np.int32), n)
    weights = np.ones(indices.size)
    weights[:2] = 2.0**1023
    graph = native_gpu.from_csr(offsets, indices, weights).prepare()
    with native_gpu.Session.native({"g": graph}, devices=(0,)) as session:
        result = session.query("g", "weighted_pr", {"tolerance_l1": 0.01})
        np.testing.assert_allclose(result.values.sum(), 1.0, rtol=0, atol=1e-13)
        metrics = result.backend_metrics
        assert metrics["host_transpose_method"] == "whole_contiguous_cusparse"
        columns = indices.nbytes + weights.nbytes
        assert (
            metrics["cusparse_transpose_original_build"]["h2d_bytes"]
            == offsets.nbytes + columns
        )
        assert metrics["digest_reused_bytes_first_prepare"] == columns
        assert metrics["digest_h2d_bytes_first_prepare"] == 0


def test_last_iterate_and_isolates(monkeypatch):
    import easygraph as eg

    from easygraph.utils import gpu_eggpu_backend as backend

    cuda = backend.eggpu_backend_enabled()
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "TRUE")
    graph = eg.DiGraph()
    graph.add_nodes_from(["left", "right"])
    assert dict(eg.pagerank(graph)) == {"left": 0.5, "right": 0.5}
    if cuda:
        assert backend.get_last_kernel_time("pagerank") == 0
    graph.add_weighted_edges_from(
        [("left", "left", 1.0), ("left", "right", 1e-8), ("right", "right", 1.0)]
    )
    alpha = 0.99999999
    # The first component satisfies a scalar affine recurrence.
    expected = 0.5
    for _ in range(20000):
        expected = (1 - alpha) / 2 + alpha * (expected / (1 + 1e-8))
    for tol in (1e-12, 0.0):
        result = eg.pagerank(
            graph, alpha=alpha, weight="weight", max_iter=20000, tol=tol
        )
        assert list(result) == list(graph)
        np.testing.assert_allclose(
            list(result.values()), [expected, 1 - expected], rtol=0, atol=2e-12
        )
        if cuda:
            assert backend.get_last_kernel_time("pagerank") > 0
    graph["left"]["right"]["weight"] = 1.0
    step = eg.pagerank(graph, weight="weight", alpha=0.5, max_iter=1, tol=0)
    assert dict(step) == {"left": 0.375, "right": 0.625}

    # The right row becomes dangling. The left score follows x' = 1/2 + x/12.
    graph["right"]["right"]["weight"] = 0.0
    for w in (1e-323, float(np.finfo(float).max)):
        graph["left"]["left"]["weight"] = w
        graph["left"]["right"]["weight"] = w / 2
        result = eg.pagerank(graph, weight="weight", alpha=0.5, max_iter=2, tol=0)
        np.testing.assert_allclose(
            list(result.values()), [157 / 288, 131 / 288], rtol=0, atol=2e-15
        )
