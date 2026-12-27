"""Numerics of committed rows and native partitioned PageRank."""

import shutil
import subprocess

from pathlib import Path

import numpy as np
import pytest


_ROWS = r"""
#include "egmgpu_pagerank_rows.h"
#include "partitioned_pagerank_reference.h"
#include "pagerank_halo_map.h"
#include "sparse_halo_layout.h"
#include "cooperative_barrier.h"
#include <cassert>
#include <thread>
using namespace easygraph::egmgpu;
using namespace gpu_easygraph::runtime;

int main() {
    // The two host builders must agree on which value the retained map sends.
    const std::vector<PageRankOutgoingPartition> cross = {
        {0, 0, 2, {0, 1, 2}, {1, 2}, {}, {0, 1, 2}, {0, 0, 1}},
        {1, 1, 2, {0, 1, 2}, {1, 0}, {}, {2, 3}, {1, 1}}};
    std::vector<double> baseline;
    for (bool materialize : {false, true}) {
        for (const auto& parts : {build_destination_owned_page_rank(cross, 4, materialize),
                                  build_destination_owned_page_rank_packed(cross, 4, materialize)}) {
            PageRankOwnerIndex index(parts);
            auto a = build_page_rank_halo_map(parts, 0, index);
            auto b = build_page_rank_halo_map(parts, 1, index);
            auto route = sparse_halo_layout({2, 2}, {2, 3}, {
                {&a.offsets, &a.source, &a.destination}, {&b.offsets, &b.source, &b.destination}});
            assert(route.halo_values == 1 && route.ranks[0].source_indices == std::vector<int>{1});
            assert(route.ranks[0].packed_indices == std::vector<int>{0});
            auto result = partitioned_page_rank_reference(parts, 4);
            if (baseline.empty()) baseline = result.values;
            assert(result.converged && result.values == baseline);
        }
    }
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double huge = std::numeric_limits<double>::max();
    const double inf = std::numeric_limits<double>::infinity();
    assert(page_rank_byte_sums_safe({0., 1., 255.}));
    assert(!page_rank_byte_sums_safe({1., tiny}));
    WeightColumn previous = WeightColumn::from_bytes(std::vector<std::uint8_t>(2050, 0));
    bool scaled = false;
    auto check = [&](double a, double b, double probability) {
        auto next = previous;
        next.apply({2049, 0}, {b, a}, true);
        const auto edit = page_rank_row_edit(0, 0, 2050, previous, next, scaled);
        assert((edit.before_shift != 0) == scaled);
        const std::vector<double> raw{a, b, 1., 1.};
        std::vector<double> weights;
        scaled = prepare_page_rank_weights({0, 2, 3, 4}, raw, weights) != 0;
        assert(scaled == (edit.after_shift != 0));
        const auto& full = scaled ? weights : raw;
        assert(raw[0] == a && raw[1] == b && std::isfinite(edit.total));
        assert(edit.total == full[0] + full[1]);
        assert(page_rank_weight(next[2049], edit.after_shift) == full[1]);
        if (edit.total)
            assert(std::abs((0.25 / edit.total) * full[0] - 0.25 * probability) < 1e-16);
        else assert(a == 0 && b == 0);
        auto parts = build_whole_contiguous_page_rank(
            {{0, 0, 3, {0, 2, 3, 4}, {1, 2, 0, 0}, full, {0, 1, 2}, {0, 0, 0}}}, 3);
        PartitionedPageRankOptions opts;
        opts.alpha = 0.5;
        opts.tolerance = 1e-15;
        opts.max_iterations = 200;
        const auto result = partitioned_page_rank_reference(parts, 3, opts);
        // Both leaves return to the hub. With a dangling hub all nodes
        // receive an extra sixth of the hub's probability.
        const double hub = edit.total ? 4./9 : 0.5;
        const double left = edit.total ? 1./6 + probability * hub / 2 : 0.25;
        assert(result.converged && std::abs(result.values[0] - hub) < 3e-15);
        assert(std::abs(result.values[1] - left) < 3e-15);
        assert(std::abs(result.values[2] - (1 - hub - left)) < 3e-15);
        previous = next;
    };
    check(tiny, 3*tiny, 0.25);
    check(1., 3*tiny, 1.);
    check(0., 3*tiny, 0.);
    check(1e-310, 1e-310, 0.5);
    check(huge, huge/2, 2./3);
    check(huge, huge, 0.5);
    check(0., 0., 0.);
    assert(!previous.sparse() && previous.packed());
    assert(page_rank_converged(1., 4., 1e308));
    try { page_rank_converged(inf, 4., 1e308); assert(false); }
    catch (const std::runtime_error&) {}
    assert(page_rank_sum({0.125, 0.25}, true) == 0.375);
    assert(page_rank_sum({0.375, 0.375}, true, true) == 0.375);
    for (bool collective : {false, true}) {
        CooperativeBarrier barrier(2);
        const std::vector<double> values{huge, collective ? inf : huge};
        auto rank = [&]() {
            try {
                barrier.arrive_and_wait_then([&]() { page_rank_sum(values, false, collective); });
                assert(false);
            } catch (const std::runtime_error& e) {
                assert(std::string(e.what()) == "Invalid PageRank residual");
            }
        };
        std::thread worker(rank);
        rank();
        worker.join();
    }
}
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="Requires a C++ compiler")
def test_row_updates_and_collective_errors(tmp_path):
    root = Path(__file__).resolve().parents[2]
    runtime = root / "gpu_easygraph" / "runtime"
    binary = tmp_path / "rows"
    subprocess.run(
        [
            "c++",
            "-std=c++11",
            "-O2",
            "-pthread",
            "-I",
            str(root / "cpp_easygraph" / "runtime"),
            "-I",
            str(runtime),
            str(runtime / "partitioned_pagerank_reference.cpp"),
            str(runtime / "cooperative_barrier.cpp"),
            "-x",
            "c++",
            "-",
            "-o",
            str(binary),
        ],
        input=_ROWS,
        text=True,
        cwd=tmp_path,
        check=True,
        timeout=120,
    )
    subprocess.run([str(binary)], cwd=tmp_path, check=True, timeout=15)


@pytest.fixture
def native(request, monkeypatch):
    import easygraph as eg

    cpp = pytest.importorskip("cpp_easygraph")
    devices = getattr(request, "param", (0,))
    if not hasattr(cpp, "cpp_egmgpu_partitioned_pagerank") or len(
        eg.gpu.info().devices
    ) < len(devices):
        pytest.skip("Requires native CUDA workers on the requested devices")
    monkeypatch.setenv("EGGPU_COMM_BACKEND", "host_staging")
    return eg.gpu, cpp, devices


@pytest.mark.gpu
def test_serial_tiny_cycle(native, monkeypatch):
    gpu, cpp, devices = native
    cycle = gpu.from_csr([0, 1, 2, 3, 4], [1, 2, 3, 0], [1e-310] * 4).prepare()
    with gpu.Session.native({"cycle": cycle}, devices=devices) as session:
        for profile, tolerance in [("1", 1e-6), ("0", 1e308)]:
            monkeypatch.setenv("EGMGPU_PAGERANK_PROFILE", profile)
            result = cpp.cpp_egmgpu_partitioned_pagerank_serial(
                cycle._native, tolerance=tolerance
            )
            assert result["converged"] and np.isfinite(result["residual"])
            np.testing.assert_allclose(result["values_dense"], 0.25, rtol=0, atol=1e-15)
            assert (result["serial_partition_device_seconds"] is not None) == (
                profile == "1"
            )
        session.query("cycle", "sssp", {"source": 0})
        session.query("cycle", "weighted_pr")
        with session.snapshot_lease("cycle") as reader:
            for view in reader.read_weights()["per_view"]:
                np.testing.assert_array_equal(view["values"], [1e-310] * 4)


@pytest.mark.gpu
@pytest.mark.parametrize("native", [(0,), (0, 1)], indirect=True)
def test_committed_strengths_match_rebuild(native, monkeypatch):
    gpu, cpp, devices = native
    monkeypatch.setenv("EGGPU_PAGERANK_ROW_SUMS", "1" if len(devices) > 1 else "0")
    monkeypatch.setenv("EGMGPU_PAGERANK_HALO_EXCHANGE", "host_sparse")
    row = np.arange(9) * 2
    col = np.array([[i % 4, i % 4 + 4] for i in range(8)]).ravel()
    weights = np.ones(16)
    base = gpu.from_csr(row, col, weights).prepare(devices=devices, graph_id="base")
    tiny, huge = float.fromhex("0x1p-1074"), float(np.finfo(float).max)
    with gpu.Session.native({"base": base}, devices=devices) as session:
        old = "base"
        initial = session.query(old, "weighted_pr")
        for i, (a, b) in enumerate(
            [
                (tiny, 3 * tiny),
                (1.0, 3 * tiny),
                (0.0, 3 * tiny),
                (huge, huge / 2),
                (huge, huge),
                (0.0, 0.0),
            ]
        ):
            new = f"edit{i}"
            session.commit_weights(
                old, new, [(0, 0, a), (0, 1, b)], storage="native_memory"
            )
            result = session.query(new, "weighted_pr", {"tolerance_l1": 1e-14})
            metrics = result.backend_metrics
            assert metrics["host_transpose_method"] == "exact_weight_patch"
            if len(devices) > 1:
                assert metrics["host_sparse_plan_cache_hit"]
            current = weights.copy()
            current[:2] = [a, b]
            rebuilt = gpu.from_csr(row, col, current).prepare(
                devices=devices, graph_id=f"full{i}"
            )
            full = cpp.cpp_egmgpu_partitioned_pagerank(
                rebuilt._native,
                tolerance=1e-14 / 8,
                max_iterations=1000,
                public_fp64_output=True,
            )
            np.testing.assert_array_equal(result.values, full["values_dense"])
            transition = np.zeros((8, 8))
            transition[np.repeat(np.arange(8), 2), col] = 0.5
            if max(a, b):
                pair = np.array([a / max(a, b), b / max(a, b)])
                transition[0, [0, 4]] = pair / pair.sum()
            else:
                transition[0] = 1 / 8
            expected = np.linalg.solve(
                np.eye(8) - 0.85 * transition.T, np.full(8, 0.15 / 8)
            )
            np.testing.assert_allclose(result.values, expected, rtol=0, atol=5e-14)
            old = new
        np.testing.assert_array_equal(
            session.query("base", "weighted_pr").values, initial.values
        )


@pytest.mark.gpu
@pytest.mark.parametrize("native", [(0, 1)], indirect=True)
@pytest.mark.parametrize(
    "n, degree, weight, patched",
    [
        (1000, 3, 3.0, True),
        (
            1000,
            4,
            2.0**520,
            True,
        ),  # One edit fits the local 25%, rescaling rewrites all four.
        (16, 3, 2.0**520, False),  # With 259 arcs only one rewrite fits.
    ],
)
def test_skewed_weight_commit(native, n, degree, weight, patched):
    gpu, _, devices = native
    # Only row 0 sends from rank 0. Rank 1 is a complete directed graph with loops.
    row = np.r_[0, np.full(n, degree), degree + n * np.arange(1, n + 1)]
    col = np.r_[1, np.arange(n, n + degree - 1), np.tile(np.arange(n, 2 * n), n)]
    base = gpu.from_csr(row, col, np.ones(col.size)).prepare(devices=devices)
    with gpu.Session.native({"base": base}, devices=devices) as session:
        session.query("base", "weighted_pr")
        session.commit_weights(
            "base", "edit", [(0, 1, weight)], storage="native_memory"
        )
        result = session.query("edit", "weighted_pr", {"tolerance_l1": 1e-12})
        method = result.backend_metrics["host_transpose_method"]
        assert (method == "exact_weight_patch") is patched

    # CPU iteration: all but the first row on the left are dangling. Each
    # right-hand row sends its mass uniformly across the right half.
    probabilities = np.ones(degree)
    probabilities[1] = weight
    probabilities /= probabilities.sum()
    x = np.full(2 * n, 1.0 / (2 * n))
    for _ in range(200):
        y = np.full_like(x, (0.15 + 0.85 * x[1:n].sum()) / x.size)
        y[n:] += 0.85 * x[n:].mean()
        y[col[:degree]] += 0.85 * x[0] * probabilities
        x = y
    np.testing.assert_allclose(result.values, x, rtol=0, atol=1e-12)


@pytest.mark.gpu
def test_weighted_undirected_uses_own_incoming_csr(native, monkeypatch):
    gpu, _, devices = native
    monkeypatch.setenv("EGMGPU_PAGERANK_VIEW", "reuse_undirected")
    monkeypatch.setenv("EGMGPU_PAGERANK_SHARE_CSR", "1")
    graph = gpu.from_csr([0, 1, 2], [1, 0], [3.0, 3.0], directed=False).prepare()
    graphs = {"g": graph, "top": graph.topology(graph_id="top")}
    with gpu.Session.native(graphs, devices=devices) as session:
        distances = session.query("g", "sssp", {"source": 0})
        ranks = session.query("g", "weighted_pr")
        np.testing.assert_array_equal(distances.values, [0.0, 3.0])
        np.testing.assert_allclose(ranks.values, [0.5, 0.5], rtol=0, atol=1e-15)
        assert ranks.backend_metrics["preparation_method"] == "transpose"
        assert not ranks.backend_metrics["csr_shared_across_functions"]
        allocations = {
            name: item["allocation_id"]
            for item in session.inventory()["per_device"][0]["allocations"]
            for name in item["components"]
        }
        for field in ("offsets", "indices"):
            assert allocations[f"sssp.{field}"] != allocations[f"pr.shared_{field}"]
        topology = session.query("top", "pr")
        assert topology.backend_metrics["csr_shared_across_functions"]
        np.testing.assert_array_equal(topology.values, ranks.values)


@pytest.mark.gpu
@pytest.mark.parametrize("native", [(0,), (0, 1)], indirect=True)
def test_lease_identity_and_one_way_commit(native, monkeypatch):
    gpu, cpp, devices = native
    monkeypatch.setenv("EGMGPU_PAGERANK_VIEW", "reuse_undirected")

    def prepare(value, placement):
        graph = gpu.from_csr([0, 1, 2], [1, 0], [value, value], directed=False)
        return graph.prepare(devices=placement, graph_id="same")

    a, b = prepare(1.0, devices), prepare(3.0, devices)
    with gpu.Session.native({"a": a, "alias": a}, devices=devices) as session:
        session.query("a", "sssp", {"source": 0})
        # Session admission rejects conflicting snapshots with the same ID and generation.
        cpp.cpp_egmgpu_partitioned_pagerank(b._native, public_fp64_output=True)
        if len(devices) == 2:
            swapped = prepare(1.0, devices[::-1])
            cpp.cpp_egmgpu_partitioned_pagerank(
                swapped._native, public_fp64_output=True
            )
        with pytest.raises(RuntimeError, match="Warm both"):
            session.snapshot_lease("a")
        assert not session.inventory()["has_active_leases"]
        foreign = {
            o["owner_id"]
            for dev in session.inventory()["per_device"]
            for o in dev["owners"]
            if o["algorithm"] == "pr" and o["kind"] == "view"
        }
        assert len(foreign) >= len(devices)
        session.query("a", "weighted_pr")
        cpp.cpp_egmgpu_partitioned_pagerank(b._native, public_fp64_output=True)
        with session.snapshot_lease("alias") as lease:
            views = lease.read_weights()["per_view"]
            assert len(views) == 2 * len(devices)
            assert foreign.isdisjoint(v["owner_id"] for v in views)
            active = {
                o["owner_id"]
                for dev in session.inventory()["per_device"]
                for o in dev["owners"]
                if o["active_leases"]
            }
            assert active == {v["owner_id"] for v in views}
            for view in views:
                np.testing.assert_array_equal(
                    view["values"], np.ones(2 // len(devices))
                )
        if len(devices) == 2:
            # Only worker 1 will fail. Worker 0 must roll back its published lease.
            owner = next(
                v["owner_id"]
                for v in views
                if v["device_id"] == 1 and v["algorithm"] == "weighted_pr"
            )
            evicted = cpp.cpp_egmgpu_managed_evict(
                [owner], devices=devices, release_idle=False
            )
            assert evicted["removed_owner_ids"] == [owner]
            with pytest.raises(RuntimeError, match="Warm both"):
                session.snapshot_lease("a")
            after = session.inventory()
            assert not after["has_active_leases"]
            assert all(
                o["active_leases"] == 0
                for d in after["per_device"]
                for o in d["owners"]
            )
            warmed = session.query("a", "weighted_pr").backend_metrics["per_device"]
            assert {d["device_id"]: d["device_view_cache_hit"] for d in warmed} == {
                0: True,
                1: False,
            }
            with session.snapshot_lease("a"):
                assert session.inventory()["has_active_leases"]
        session.commit_weights("a", "edit", [(0, 0, 2.0)], storage="native_memory")
        np.testing.assert_allclose(
            session.query("edit", "weighted_pr").values, [0.5, 0.5], rtol=0, atol=1e-15
        )


@pytest.mark.gpu
@pytest.mark.parametrize("native", [(0, 1)], indirect=True)
@pytest.mark.parametrize("output_mode", ["legacy", "auto"])
def test_retained_sparse_maps_and_probe(native, monkeypatch, output_mode):
    gpu, cpp, devices = native
    monkeypatch.setenv("EGMGPU_WORKSPACE_POLICY", "per_worker")
    monkeypatch.setenv("EGMGPU_PAGERANK_HALO_EXCHANGE", "host_sparse")
    monkeypatch.setenv("EGMGPU_PAGERANK_SPARSE_STATE", "retained")
    monkeypatch.delenv("EGMGPU_PAGERANK_HOST_WEIGHT_STORAGE", raising=False)
    monkeypatch.delenv("EGMGPU_PAGERANK_DEVICE_METADATA", raising=False)
    cross = gpu.from_csr([0, 1, 2, 3, 4], [1, 2, 3, 2]).prepare(
        devices=devices, graph_id="cross"
    )
    with gpu.Session.native(
        {"cross": cross}, devices=devices, output_mode=output_mode
    ) as session:
        first = session.query("cross", "pr")
        initial = first.backend_metrics
        assert initial["device_metadata_policy"] == (
            "full" if output_mode == "legacy" else "pull_only"
        )
        assert initial["host_incoming_weight_bytes"] == 0
        assert initial["host_sparse_map_h2d_bytes_per_call"] == 8
        stats = cpp.cpp_egmgpu_partitioned_state_stats
        assert stats()["prepared_pagerank_host_views"] == 1
        proof = cpp.cpp_egmgpu_probe_sparse_retained_leases(cross._native)
        assert proof["status"] == "PASS_ACTIVE_LEASE_PROBE"
        assert all(r["wrong_plan_rejected_without_publication"] for r in proof["ranks"])
        assert stats()["prepared_pagerank_host_views"] == 1
        for storage, size in [("materialized", 32), ("implicit", 0)]:
            monkeypatch.setenv("EGMGPU_PAGERANK_HOST_WEIGHT_STORAGE", storage)
            result = session.query("cross", "pr")
            np.testing.assert_array_equal(result.values, first.values)
            metrics = result.backend_metrics
            assert metrics["host_incoming_weight_bytes"] == size
            assert metrics["host_sparse_plan_key"] == initial["host_sparse_plan_key"]
            assert tuple(metrics["host_sparse_map_cache_hits"]) == (True, True)
            assert metrics["host_sparse_map_h2d_bytes_per_call"] == 0
        # Changing only the host transpose builder also preserves the packed route.
        monkeypatch.setenv(
            "EGMGPU_PAGERANK_HOST_TRANSPOSE",
            "general" if output_mode == "auto" else "auto",
        )
        switched = session.query("cross", "pr")
        np.testing.assert_array_equal(switched.values, first.values)
        assert switched.backend_metrics["host_sparse_map_h2d_bytes_per_call"] == 0

        session.free_memory("cross")
        with pytest.raises(ValueError, match="completed retained sparse query"):
            cpp.cpp_egmgpu_probe_sparse_retained_leases(cross._native)
        assert all(d["view_count"] == 0 for d in session.inventory()["per_device"])


@pytest.mark.gpu
@pytest.mark.parametrize("native", [(0, 1)], indirect=True)
@pytest.mark.parametrize(
    "schedule,backend",
    [
        ("legacy", "host_staging"),
        ("streamed", "host_staging"),
        ("streamed", "peer_to_peer"),
    ],
)
def test_zero_halo_and_partial_view_hit(native, monkeypatch, schedule, backend):
    gpu, cpp, devices = native
    if backend == "peer_to_peer":
        peer = cpp.cpp_egmgpu_probe_topology()["peer_access"]
        if not (peer[0][1] and peer[1][0]):
            pytest.skip("Requires bidirectional peer access")
    monkeypatch.setenv("EGGPU_COMM_BACKEND", backend)
    monkeypatch.setenv("EGMGPU_PAGERANK_HALO_EXCHANGE", "peer_gather")
    monkeypatch.setenv("EGMGPU_PAGERANK_SCALAR_REDUCTION", "host")
    monkeypatch.setenv("EGMGPU_PAGERANK_SCHEDULE", schedule)
    monkeypatch.delenv("EGMGPU_PAGERANK_HOST_WEIGHT_STORAGE", raising=False)
    graphs = {
        name: gpu.from_csr([0, 1, 2, 3, 4], [1, dst, 3, 2]).prepare(
            devices=devices, graph_id=name
        )
        for name, dst in [("local", 0), ("cross", 2)]
    }
    with gpu.Session.native(graphs, devices=devices, output_mode="legacy") as session:
        first = session.query("local", "pr")
        assert first.backend_metrics["runtime_communication_backend"] == backend
        assert first.backend_metrics["communication_backend"] == "host_staging"
        assert first.backend_metrics["halo_exchange"] == "global_no_halo_skip"
        assert first.backend_metrics["peer_to_peer_bytes"] == 0
        assert first.backend_metrics["host_scalar_bytes"] > 0
        assert first.backend_metrics["host_staging_bytes"] == 0
        assert first.backend_metrics["host_incoming_weight_bytes"] == 0
        np.testing.assert_array_equal(first.values, [0.25] * 4)
        owner = next(
            o
            for dev in session.inventory()["per_device"]
            for o in dev["owners"]
            if o["kind"] == "view" and o["device_id"] == 0
        )
        cpp.cpp_egmgpu_managed_evict(
            [owner["owner_id"]], devices=devices, release_idle=False
        )
        metrics = session.query("local", "pr").backend_metrics
        assert not metrics["device_view_cache_hit"]
        assert {
            d["device_id"]: d["device_view_cache_hit"] for d in metrics["per_device"]
        } == {0: False, 1: True}
        assert (
            sum(d["shared_array_hits"] for d in metrics["per_device"])
            == metrics["shared_array_hits"]
        )
        cross = session.query("cross", "pr")
        assert cross.backend_metrics["communication_backend"] == backend
        if backend == "peer_to_peer":
            assert (
                cross.backend_metrics["peer_to_peer_bytes"]
                == 8 * cross.backend_metrics["iterations"]
            )
        else:
            assert (
                cross.backend_metrics["host_staging_bytes"]
                == 40 * cross.backend_metrics["iterations"]
            )
        x = cross.values
        incoming = np.array([0, x[0], x[1] + x[3], x[2]])
        assert np.abs(x - 0.85 * incoming - 0.15 / 4).sum() <= 1e-9
        monkeypatch.setenv("EGMGPU_PAGERANK_HOST_WEIGHT_STORAGE", "materialized")
        control = session.query("cross", "pr")
        assert control.backend_metrics["host_incoming_weight_bytes"] == 32
        np.testing.assert_array_equal(control.values, cross.values)
        assert control.backend_metrics["residual"] == cross.backend_metrics["residual"]


@pytest.mark.gpu
def test_pagerank_host_cache_survives_only_completed_calls(native, monkeypatch):
    gpu, cpp, devices = native
    if cpp.cpp_egmgpu_runtime_status()["running"]:
        pytest.skip("Requires a private runtime for the shutdown check")
    cycle = gpu.from_csr([0, 1, 2], [1, 0], [1e308, 1e-310]).prepare(devices=devices)

    def plans():
        return cpp.cpp_egmgpu_partitioned_state_stats()["prepared_pagerank_host_views"]

    def fail(run):
        # The fixed worker reads this policy after acquiring its device view.
        with monkeypatch.context() as env:
            env.setenv("EGMGPU_PAGERANK_PULL", "invalid")
            with pytest.raises(
                (ValueError, RuntimeError), match="EGMGPU_PAGERANK_PULL"
            ):
                run(cycle._native)

    monkeypatch.setenv("EGMGPU_PAGERANK_PULL", "split")
    cpp.cpp_egmgpu_runtime_start(devices=devices, backend="host_staging")
    try:
        for index, run in enumerate(
            (
                cpp.cpp_egmgpu_partitioned_pagerank,
                cpp.cpp_egmgpu_partitioned_pagerank_serial,
            )
        ):
            fail(run)
            assert plans() == index
            first = run(cycle._native)
            assert not first["host_view_cache_hit"]
            np.testing.assert_allclose(first["values_dense"], 0.5, rtol=0, atol=1e-15)
            fail(run)
            assert plans() == index + 1
            assert run(cycle._native)["host_view_cache_hit"]
    finally:
        cpp.cpp_egmgpu_runtime_shutdown()
    cpp.cpp_egmgpu_runtime_start(devices=devices, backend="host_staging")
    try:
        assert plans() == 0
    finally:
        cpp.cpp_egmgpu_runtime_shutdown()
